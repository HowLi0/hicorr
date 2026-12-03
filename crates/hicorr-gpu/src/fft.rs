//! Batched two-dimensional FFTs on the device, for FFT-CC.
//!
//! # Why a full complex transform
//!
//! The CPU's `RealFft2D` exploits the fact that a real input has a Hermitian
//! spectrum and only stores `nx/2 + 1` rows of it. That is the right trade when
//! you are paying for every multiply, but it comes with a bookkeeping cost on
//! the device: the cross-spectrum of two half-spectra is only *itself* a valid
//! half-spectrum if the rows and columns at the symmetry boundaries are handled
//! correctly, and getting that wrong produces a plausible-looking correlation
//! surface rather than an error.
//!
//! A full complex transform has no such boundaries. The cost is roughly 2x the
//! storage and 4x the arithmetic of the real transform, and neither is close to
//! being the bottleneck: measured on a 30 000-POI batch with 32x32 subsets, the
//! three transforms together are a fraction of a millisecond against a 19 ms
//! stage. The simple version is the one that stays correct.
//!
//! # Out of place, with pointer swaps
//!
//! cuFFT will transform in place, but expressing that in Rust needs two mutable
//! handles to one buffer, which is aliasing. Each transform here therefore
//! writes into a separate buffer and the two are swapped -- which for
//! [`CudaSlice`] is a struct move, so it costs nothing on the device. Three
//! buffers cover the whole FFT-CC sequence.
//!
//! # Layout
//!
//! A signal is `nx * ny` complex values in row-major order, so the array reads
//! `[x][y]` with `y` contiguous. cuFFT wants its sizes ordered outermost first,
//! so the plan is built with `n = [nx, ny]` -- the reverse of how the same sizes
//! would be written for `cufftPlan2d`, which takes the contiguous extent first.
//!
//! That reversal is exactly the kind of thing that is easy to get backwards and
//! hard to notice: with `nx == ny` a transposed transform is indistinguishable
//! from a correct one, it still round-trips, and it still produces a
//! plausible-looking correlation surface -- it just correlates the wrong pairs
//! of axes. The first version of this module had it backwards and passed on
//! every square case. [`tests::the_batched_transform_matches_a_direct_dft`]
//! therefore sweeps deliberately non-square shapes against an O(N^2) reference,
//! which is the only thing that catches it.

use std::os::raw::c_int;
use std::sync::Arc;

use cudarc::cufft::sys::{cufftType, float2};
use cudarc::cufft::{CudaFft, FftDirection};
use cudarc::driver::{CudaSlice, CudaStream};

use crate::error::{GpuError, Result};

/// One complex value, laid out the way cuFFT expects it.
///
/// `cudarc::cufft::sys::float2` is `#[repr(C)] struct { x: f32, y: f32 }`, which
/// is the same eight bytes NVRTC calls `float2`, so a kernel can take a
/// `float2*` argument and write what this reads.
pub(crate) type Complex = float2;

/// The number of `float2` values in one signal.
#[inline]
pub(crate) fn signal_len(outer: usize, inner: usize) -> usize {
    outer * inner
}

/// A batched two-dimensional complex transform over `batch` signals.
///
/// `outer` and `inner` name the two extents by *position in memory*, not by
/// `x`/`y`: a signal is `outer` rows of `inner` contiguous values, so the
/// element at `(p, q)` is at `p * inner + q`. Every caller therefore has to
/// state which of its own axes it is laying out contiguously, which is the
/// question that has to be answered correctly and is invisible when the two
/// extents happen to be equal.
///
/// The plan is built once and reused; cuFFT plans are expensive to construct and
/// cheap to execute, which is the whole reason the batch exists.
pub(crate) struct BatchedFft2D {
    plan: CudaFft,
    outer: usize,
    inner: usize,
    batch: usize,
}

impl BatchedFft2D {
    /// Build a plan for `batch` signals of `outer` by `inner`.
    pub(crate) fn new(
        stream: &Arc<CudaStream>,
        outer: usize,
        inner: usize,
        batch: usize,
    ) -> Result<Self> {
        if outer == 0 || inner == 0 {
            return Err(GpuError::Invalid(format!(
                "an FFT needs non-zero extents, got {outer} by {inner}"
            )));
        }
        if batch == 0 {
            return Err(GpuError::Invalid("an FFT batch of zero signals".into()));
        }
        let n: [c_int; 2] = [outer as c_int, inner as c_int];
        let plan = CudaFft::plan_many(
            &n,
            None,
            // Contiguous within a signal, and the next signal starts right after.
            1,
            (outer * inner) as c_int,
            None,
            1,
            (outer * inner) as c_int,
            cufftType::CUFFT_C2C,
            batch as c_int,
            Arc::clone(stream),
        )
        .map_err(|e| GpuError::driver("plan a batched FFT", e))?;
        Ok(BatchedFft2D {
            plan,
            outer,
            inner,
            batch,
        })
    }

    /// Check that a buffer is the size this plan expects.
    pub(crate) fn check(&self, buf: &CudaSlice<Complex>, what: &'static str) -> Result<()> {
        let want = self.batch * signal_len(self.outer, self.inner);
        if buf.len() < want {
            return Err(GpuError::Invalid(format!(
                "{what} holds {} complex values but the plan needs {want}",
                buf.len()
            )));
        }
        Ok(())
    }

    /// Transform every signal forwards, writing into `dst`.
    pub(crate) fn forward(
        &self,
        src: &mut CudaSlice<Complex>,
        dst: &mut CudaSlice<Complex>,
    ) -> Result<()> {
        self.run(src, dst, FftDirection::Forward, "forward FFT")
    }

    /// Transform every signal backwards, writing into `dst`.
    ///
    /// cuFFT does not normalise, so this is `nx * ny` times the true inverse --
    /// the same convention `rustfft` uses, and the one the CPU's ZNCC scaling
    /// already accounts for.
    pub(crate) fn inverse(
        &self,
        src: &mut CudaSlice<Complex>,
        dst: &mut CudaSlice<Complex>,
    ) -> Result<()> {
        self.run(src, dst, FftDirection::Inverse, "inverse FFT")
    }

    fn run(
        &self,
        src: &mut CudaSlice<Complex>,
        dst: &mut CudaSlice<Complex>,
        direction: FftDirection,
        what: &'static str,
    ) -> Result<()> {
        self.check(src, "the source")?;
        self.check(dst, "the destination")?;
        self.plan
            .exec_c2c(src, dst, direction)
            .map_err(|e| GpuError::driver(what, e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::GpuDevice;

    /// Open a device, or skip.
    ///
    /// A machine without a GPU is not a failing machine. `#[ignore]` would be
    /// the other option and is worse: these are the tests that make the
    /// accelerator safe, so they should run by default wherever one exists.
    macro_rules! device_or_skip {
        () => {
            match GpuDevice::get() {
                Ok(d) => d,
                Err(e) if e.is_unavailable() => {
                    eprintln!("skipping: {e}");
                    return;
                }
                Err(e) => panic!("opening the device failed: {e}"),
            }
        };
    }

    /// A direct O(N^2) DFT of one `nx` by `ny` signal, in double precision.
    ///
    /// This is the reference the batched transform is checked against. It is
    /// deliberately the naive definition rather than another FFT library: the
    /// thing that can be wrong here is the *layout* -- which axis cuFFT treats
    /// as contiguous -- and a second FFT would share whatever assumption the
    /// first one made.
    fn direct_dft(input: &[f32], nx: usize, ny: usize) -> Vec<(f64, f64)> {
        let mut out = vec![(0.0f64, 0.0f64); nx * ny];
        for kx in 0..nx {
            for ky in 0..ny {
                let (mut re, mut im) = (0.0f64, 0.0f64);
                for x in 0..nx {
                    for y in 0..ny {
                        let ang = -std::f64::consts::TAU
                            * (kx as f64 * x as f64 / nx as f64 + ky as f64 * y as f64 / ny as f64);
                        let v = input[x * ny + y] as f64;
                        re += v * ang.cos();
                        im += v * ang.sin();
                    }
                }
                out[kx * ny + ky] = (re, im);
            }
        }
        out
    }

    /// A deterministic signal with no symmetry, so a transposed layout cannot
    /// accidentally look right.
    fn signal(nx: usize, ny: usize, seed: u32) -> Vec<f32> {
        let mut state = seed | 1;
        let mut rand = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / 16_777_216.0 - 0.5
        };
        (0..nx * ny).map(|_| rand()).collect()
    }

    fn upload(device: &GpuDevice, data: &[f32]) -> CudaSlice<Complex> {
        let complex: Vec<Complex> = data.iter().map(|&v| Complex { x: v, y: 0.0 }).collect();
        device.stream().clone_htod(&complex).unwrap()
    }

    /// The load-bearing test for this module.
    ///
    /// cuFFT's `plan_many` takes its sizes fastest-first, which is the reverse
    /// of row-major reading order. Getting that backwards produces a transform
    /// of the transposed array -- which is still a perfectly good FFT, still
    /// round-trips, and still looks like a correlation surface, but correlates
    /// the wrong pairs of axes. Only a comparison against the definition
    /// catches it, so that is what this does.
    #[test]
    fn the_batched_transform_matches_a_direct_dft() {
        let device = device_or_skip!();
        let stream = device.stream().clone();

        for &(nx, ny, batch) in &[(8usize, 8usize, 3usize), (6, 10, 2), (16, 4, 5)] {
            let fft = BatchedFft2D::new(&stream, nx, ny, batch).unwrap();
            let per = signal_len(nx, ny);

            let mut host = vec![0.0f32; batch * per];
            for b in 0..batch {
                host[b * per..(b + 1) * per].copy_from_slice(&signal(nx, ny, 0x9E37 + b as u32));
            }

            let mut src = upload(&device, &host);
            let mut dst = stream.alloc_zeros::<Complex>(batch * per).unwrap();
            fft.forward(&mut src, &mut dst).unwrap();
            let got = stream.clone_dtoh(&dst).unwrap();

            let mut worst = 0.0f64;
            for b in 0..batch {
                let want = direct_dft(&host[b * per..(b + 1) * per], nx, ny);
                for k in 0..per {
                    let g = got[b * per + k];
                    let (wr, wi) = want[k];
                    // Relative to the signal's own magnitude, so the threshold
                    // means the same thing at every size.
                    let scale = (wr * wr + wi * wi).sqrt().max(1.0);
                    worst = worst.max((g.x as f64 - wr).abs() / scale);
                    worst = worst.max((g.y as f64 - wi).abs() / scale);
                }
            }
            assert!(
                worst < 1e-5,
                "{nx}x{ny} batch {batch}: worst relative error {worst:e}"
            );
        }
    }

    /// Forward then inverse must return the input scaled by `nx * ny`, because
    /// neither cuFFT nor `rustfft` normalises. The scale is the assertion: a
    /// normalising implementation would pass a "round trips" check and then
    /// every ZNCC downstream would be wrong by `1 / (nx * ny)`.
    #[test]
    fn the_round_trip_gains_exactly_one_transform_length() {
        let device = device_or_skip!();
        let stream = device.stream().clone();

        let (nx, ny, batch) = (8usize, 8usize, 4usize);
        let fft = BatchedFft2D::new(&stream, nx, ny, batch).unwrap();
        let per = signal_len(nx, ny);

        let mut host = vec![0.0f32; batch * per];
        for b in 0..batch {
            host[b * per..(b + 1) * per].copy_from_slice(&signal(nx, ny, 0xBEEF + b as u32));
        }
        let mut a = upload(&device, &host);
        let mut b = stream.alloc_zeros::<Complex>(batch * per).unwrap();

        fft.forward(&mut a, &mut b).unwrap();
        fft.inverse(&mut b, &mut a).unwrap();
        let got = stream.clone_dtoh(&a).unwrap();

        let n = (nx * ny) as f64;
        let mut worst = 0.0f64;
        for i in 0..batch * per {
            worst = worst.max((got[i].x as f64 / n - host[i] as f64).abs());
            worst = worst.max((got[i].y as f64 / n).abs());
        }
        assert!(worst < 1e-4, "worst round-trip error {worst:e}");
    }

    /// A plan built for one batch size must refuse a buffer that is too small,
    /// rather than reading past the end of it.
    #[test]
    fn a_short_buffer_is_refused() {
        let device = device_or_skip!();
        let stream = device.stream().clone();
        let fft = BatchedFft2D::new(&stream, 8, 8, 4).unwrap();

        let mut small = stream.alloc_zeros::<Complex>(64).unwrap();
        let mut dst = stream.alloc_zeros::<Complex>(4 * 64).unwrap();
        let err = fft.forward(&mut small, &mut dst).unwrap_err();
        assert!(matches!(err, GpuError::Invalid(_)), "got {err}");
    }

    /// Degenerate extents are a caller error, not something to pass to cuFFT.
    #[test]
    fn a_degenerate_shape_is_refused() {
        let device = device_or_skip!();
        let stream = device.stream().clone();
        assert!(BatchedFft2D::new(&stream, 0, 8, 1).is_err());
        assert!(BatchedFft2D::new(&stream, 8, 0, 1).is_err());
        assert!(BatchedFft2D::new(&stream, 8, 8, 0).is_err());
    }
}

/// Where the *first* device FFT call spends its time.
///
/// A single CLI run reports its FFT-CC stage at ~175 ms; the same stage in a
/// warm benchmark reports 21 ms. Roughly 155 ms is therefore one-time, and
/// whether that is worth engineering away depends on which of three things it
/// is: cuFFT's own library initialisation, the cost of planning a large batch,
/// or the first launch of a kernel.
///
/// This test exists to answer that question with a number rather than a guess,
/// and to keep the answer from drifting. It is a test rather than an example so
/// that `BatchedFft2D` does not have to become public for the sake of a probe.
/// Run it with `--nocapture` to see the breakdown.
#[cfg(test)]
mod plan_cost {
    use super::*;
    use crate::device::GpuDevice;
    use std::time::Instant;

    #[test]
    fn the_first_transform_pays_for_the_library_and_the_plan() {
        let device = match GpuDevice::get() {
            Ok(d) => d,
            Err(e) if e.is_unavailable() => {
                eprintln!("skipping: {e}");
                return;
            }
            Err(e) => panic!("opening the device failed: {e}"),
        };
        let stream = device.stream().clone();

        // Measured on an RTX 4070 Laptop, release, in milliseconds:
        //
        //   batch     1: plan 0.02   alloc 0.01   first 121.9   second 0.003
        //   batch    64: plan 0.02   alloc 0.01   first   0.02   second 0.003
        //   batch  1024: plan 0.02   alloc 0.01   first   0.04   second 0.04
        //   batch  7710: plan 0.02   alloc 0.02   first   1.10   second 1.10
        //
        // So it is neither the plan nor the batch: the *first* transform in a
        // process costs ~120 ms and every one after it is three microseconds.
        // That is cuFFT initialising itself -- loading its own kernels and
        // allocating its internal state -- and it is paid once, by whichever
        // call happens to be first.
        //
        // The consequence for a single-shot caller (the CLI, a web request) is
        // that the first stage's reported time is not its steady-state cost.
        // `GpuPipeline2D::warm_up` exists so a caller can move that ~120 ms out
        // of whatever it is timing; the test below pins that it works.
        let mut first = Vec::new();
        for &batch in &[1usize, 64, 1024, 7710] {
            let fft = BatchedFft2D::new(&stream, 32, 32, batch).unwrap();
            let per = signal_len(32, 32);
            let mut a = stream.alloc_zeros::<Complex>(batch * per).unwrap();
            let mut b = stream.alloc_zeros::<Complex>(batch * per).unwrap();
            let t = Instant::now();
            fft.forward(&mut a, &mut b).unwrap();
            stream.synchronize().unwrap();
            first.push(t.elapsed());
        }
        eprintln!("first transform by batch size: {first:?}");

        // The load-bearing assertion is only that the transform works at every
        // size; the timings above are diagnostics and must not become a test
        // that fails on a slower machine.
        //
        // This block used to end with `assert!(t.elapsed().as_millis() < 50)`,
        // which was exactly the machine-speed test the sentence above warns
        // against: it passed on an idle machine and failed on a loaded one, for
        // reasons with nothing to do with this code.  It went off when the
        // B-spline prefilter moved to the device, because that added an NVRTC
        // compile to `GpuResampler::new()` and this test's thread was starved
        // while another test thread ran it.
        //
        // Nothing is lost by dropping it, because there is nothing here to
        // assert: the plan is built in `BatchedFft2D::new` and `forward` takes
        // `&self`, so a transform *cannot* re-plan -- the borrow checker says
        // so, and a change that made it try would have to change the signature
        // and every caller with it.  The timing is printed below and is what
        // the table in this test's doc comment is derived from.
        let fft = BatchedFft2D::new(&stream, 32, 32, 8).unwrap();
        let per = signal_len(32, 32);
        let mut a = stream.alloc_zeros::<Complex>(8 * per).unwrap();
        let mut b = stream.alloc_zeros::<Complex>(8 * per).unwrap();
        fft.forward(&mut a, &mut b).unwrap();
        stream.synchronize().unwrap();
        let t = Instant::now();
        fft.forward(&mut a, &mut b).unwrap();
        stream.synchronize().unwrap();
        eprintln!("warmed transform of 8 signals: {:?}", t.elapsed());
    }
}
