//! The cubic B-spline prefilter, on the device.
//!
//! # Why this exists
//!
//! IC-GN resamples the *target* through a cubic B-spline interpolant, which
//! means it needs the target's control net -- one float per pixel -- and the
//! control net is not the image: it is the image run through the inverse of the
//! B-spline autocorrelation sequence. Someone has to compute it.
//!
//! Until this module existed, that someone was the host. The device path built
//! the control net with [`hicorr_core::interp::Bspline2D`] and then uploaded it,
//! so a frame paid for a host-side pass over every pixel *and* four bytes per
//! pixel of transfer, to hand the device a number the device could have derived
//! from an image it already had. Measured on an RTX 4070 Laptop with a
//! 1024x1024 target, that was **4.70 ms of a 10.72 ms frame** -- the single
//! largest item in the frame, larger than the refinement it was feeding.
//!
//! The host filter was also not fast at the thing it was doing: 12.3 ns per
//! pixel single-threaded, which is about sixty cycles for thirty
//! multiply-accumulates, and it stopped scaling at 3.4x on sixteen threads
//! (and got *slower* at thirty-two).
//!
//! # What this does not change
//!
//! The filter. The taps come from
//! [`hicorr_core::interp::bspline::BSPLINE_PREFILTER`] -- see
//! [`crate::kernels::bspline_prefilter`] for why the kernel source is generated
//! from that constant rather than repeating the numbers -- and the boundary
//! handling mirrors the host's `mirror_index` exactly. The two are compared
//! sample by sample in the tests below, because "the accelerator may not change
//! the answer" is the rule this crate is built on.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, PushKernelArg};

use crate::device::{DeviceInfo, GpuDevice, Kernels};
use crate::error::{GpuError, Result};
use crate::kernels;

/// Threads per block, matching the other kernels in this crate.
const BLOCK: u32 = 256;

/// The cubic B-spline prefilter, resident on the device.
///
/// Holds the pass-1 scratch so that a frame does not allocate; the control net
/// itself can either be held here ([`GpuBsplinePrefilter::prepare`]) or written
/// straight into a caller's buffer
/// ([`GpuBsplinePrefilter::compute_into`]), which is what the resampler does so
/// the result lands where its interpolation kernel reads it.
pub struct GpuBsplinePrefilter {
    device: Arc<GpuDevice>,
    kernels: Arc<Kernels>,
    /// Where [`GpuBsplinePrefilter::prepare`] puts an image it was given on the
    /// host, so that the upload happens into a buffer that already exists.
    staging: CudaSlice<f32>,
    /// Pass-1 output, reused across frames.
    tmp: CudaSlice<f32>,
    /// The control net produced by [`GpuBsplinePrefilter::prepare`].
    coef: CudaSlice<f32>,
    dims: (usize, usize),
}

impl GpuBsplinePrefilter {
    /// Open the device and compile the kernel.
    ///
    /// Returns [`GpuError::Unavailable`] when there is no usable device, which
    /// callers should treat as "use the CPU" rather than as a failure.
    pub fn new() -> Result<Self> {
        let device = GpuDevice::get()?;
        // `module_ieee`: the host filter is plain Rust arithmetic and does not
        // contract, so the device must not either. See `GpuDevice::ieee_options`.
        let kernels =
            device.module_ieee("bspline_prefilter", &kernels::bspline_prefilter())?;
        // Cloned rather than borrowed: `device` is moved into the struct at the
        // end of this function, and the closure below outlives that move. The
        // clone is one refcount bump at open time.
        let stream = Arc::clone(device.stream());
        let alloc = |what: &'static str| {
            stream
                .alloc_zeros::<f32>(1)
                .map_err(|e| GpuError::driver(what, e))
        };
        let staging = alloc("alloc prefilter staging")?;
        let tmp = alloc("alloc prefilter scratch")?;
        let coef = alloc("alloc prefilter output")?;
        Ok(GpuBsplinePrefilter {
            device,
            kernels,
            staging,
            tmp,
            coef,
            dims: (0, 0),
        })
    }

    /// What the device says about itself.
    pub fn device_info(&self) -> &DeviceInfo {
        self.device.info()
    }

    /// The size of the control net [`GpuBsplinePrefilter::prepare`] last
    /// computed, or `(0, 0)` if it has not been called.
    ///
    /// Deliberately unaffected by [`GpuBsplinePrefilter::compute_into`], which
    /// writes to the caller's buffer and leaves nothing here -- see that
    /// method for why.
    pub fn dims(&self) -> (usize, usize) {
        self.dims
    }

    /// The control net computed by [`GpuBsplinePrefilter::prepare`],
    /// device-resident.
    pub fn coefficients(&self) -> &CudaSlice<f32> {
        &self.coef
    }

    /// Compute the control net of `image` and keep it here.
    pub fn prepare(&mut self, image: &[f32], width: usize, height: usize) -> Result<()> {
        let n = check(image.len(), width, height)?;
        let stream = self.device.stream();
        grow(&mut self.staging, n, "grow prefilter staging", stream)?;
        stream
            .memcpy_htod(&image[..n], &mut self.staging.slice_mut(0..n))
            .map_err(|e| GpuError::driver("upload prefilter source", e))?;
        grow(&mut self.tmp, n, "grow prefilter scratch", stream)?;
        grow(&mut self.coef, n, "grow prefilter output", stream)?;
        Self::run_on(
            &self.device,
            &self.kernels,
            &self.staging,
            &mut self.tmp,
            &mut self.coef,
            width,
            height,
        )?;
        self.dims = (width, height);
        Ok(())
    }

    /// Compute the control net of `image` into a device buffer the caller owns.
    ///
    /// # Why this exists alongside `prepare`
    ///
    /// The resampler already owns the buffer its interpolation kernel reads, and
    /// it wants the control net to land *there*.  The alternative -- computing
    /// into this object and then copying -- would be a device-to-device pass
    /// over every pixel to avoid a borrow that splitting the field access
    /// already solves.
    ///
    /// `dst` must hold at least `width * height` values.
    ///
    /// # It does not become "the control net this object holds"
    ///
    /// [`GpuBsplinePrefilter::dims`], [`GpuBsplinePrefilter::coefficients`] and
    /// [`GpuBsplinePrefilter::download_coefficients`] describe the most recent
    /// [`GpuBsplinePrefilter::prepare`] and nothing else, so this deliberately
    /// leaves them alone.  Recording the size here without recording the data
    /// would let a `download_coefficients` after a `compute_into` copy out a
    /// *different* image's control net, sized as if it were this one -- a wrong
    /// answer with no error, which is the failure mode this crate's tests exist
    /// to prevent.  A caller that wants the numbers calls `prepare`.
    pub fn compute_into(
        &mut self,
        image: &[f32],
        dst: &mut CudaSlice<f32>,
        width: usize,
        height: usize,
    ) -> Result<()> {
        let n = check(image.len(), width, height)?;
        if dst.len() < n {
            return Err(GpuError::Invalid(format!(
                "the destination for a {width} by {height} control net holds only {} values",
                dst.len()
            )));
        }
        let stream = self.device.stream();
        grow(&mut self.staging, n, "grow prefilter staging", stream)?;
        stream
            .memcpy_htod(&image[..n], &mut self.staging.slice_mut(0..n))
            .map_err(|e| GpuError::driver("upload prefilter source", e))?;
        grow(&mut self.tmp, n, "grow prefilter scratch", stream)?;
        // `staging`, `tmp`, `device` and `kernels` are separate fields, so
        // borrowing one mutably and another immutably at the same time is
        // something the borrow checker can see through.
        Self::run_on(
            &self.device,
            &self.kernels,
            &self.staging,
            &mut self.tmp,
            dst,
            width,
            height,
        )
    }

    /// Copy the most recent control net back to the host.
    ///
    /// For tests and for a caller that wants the numbers rather than the
    /// interpolation; the pipeline never calls it.
    pub fn download_coefficients(&self, out: &mut [f32]) -> Result<()> {
        let (w, h) = self.dims;
        let n = w * h;
        if n == 0 {
            return Err(GpuError::Invalid(
                "no control net has been computed yet".into(),
            ));
        }
        if out.len() < n {
            return Err(GpuError::Invalid(format!(
                "the control net is {n} values but the destination holds {}",
                out.len()
            )));
        }
        self.device
            .stream()
            .memcpy_dtoh(&self.coef.slice(0..n), &mut out[..n])
            .map_err(|e| GpuError::driver("download control net", e))
    }

    /// The two launches, with no assumption about where the buffers live.
    ///
    /// An associated function rather than a method so that the scratch borrow
    /// and the destination borrow can come from different places: both are
    /// fields of `self` in [`GpuBsplinePrefilter::prepare`], and the
    /// destination belongs to the resampler in
    /// [`crate::pipeline::GpuPipeline2D::set_target`].
    fn run_on(
        device: &GpuDevice,
        kernels: &Kernels,
        src: &CudaSlice<f32>,
        tmp: &mut CudaSlice<f32>,
        dst: &mut CudaSlice<f32>,
        width: usize,
        height: usize,
    ) -> Result<()> {
        let stream = device.stream();
        let cfg = launch_config((width * height) as u32);
        let (w, h) = (width as i32, height as i32);

        let fx = kernels.function("bspline_prefilter_x")?;
        let fy = kernels.function("bspline_prefilter_y")?;
        // SAFETY: each kernel writes exactly one value per thread, at
        // `t = blockIdx.x * blockDim.x + threadIdx.x`, guarded by `t < total`,
        // and every read is `mirror_index`d into `[0, width)` / `[0, height)`.
        // `tmp` and `dst` are both at least `total` long -- checked by the
        // callers -- and the contract on this function says neither aliases
        // `src`.
        unsafe {
            stream
                .launch_builder(fx)
                .arg(src)
                .arg(&mut *tmp)
                .arg(&w)
                .arg(&h)
                .launch(cfg)
                .map_err(|e| GpuError::driver("launch prefilter x", e))?;
            // The y pass reads the x pass's output. Both are on the same
            // stream, so it is ordered after without an explicit synchronise.
            stream
                .launch_builder(fy)
                .arg(&*tmp)
                .arg(&mut *dst)
                .arg(&w)
                .arg(&h)
                .launch(cfg)
                .map_err(|e| GpuError::driver("launch prefilter y", e))?;
        }
        Ok(())
    }
}

/// Check a source plane's length and the image shape, returning `w * h`.
fn check(src_len: usize, width: usize, height: usize) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(GpuError::Invalid(format!(
            "a control net needs a non-empty image, got {width} by {height}"
        )));
    }
    let n = width * height;
    if src_len < n {
        return Err(GpuError::Invalid(format!(
            "a {width} by {height} image needs {n} values, got {src_len}"
        )));
    }
    Ok(n)
}

/// Grow a device buffer to at least `n` values, or leave it alone if it is
/// already big enough.
fn grow(
    buf: &mut CudaSlice<f32>,
    n: usize,
    what: &'static str,
    stream: &Arc<CudaStream>,
) -> Result<()> {
    if buf.len() < n {
        *buf = stream
            .alloc_zeros::<f32>(n)
            .map_err(|e| GpuError::driver(what, e))?;
    }
    Ok(())
}

/// One thread per output sample, in blocks of [`BLOCK`].
///
/// # Why this grid is left unbounded
///
/// [`crate::resample`] clamps its own grid at `MAX_BLOCKS` because an unbounded
/// one cost it 20-25% -- but that kernel asked for ~950 000 blocks on a large
/// batch, while this one asks for 16 384 at 2048x2048. Bounding it here was
/// tried, measured, and reverted:
///
/// | image | grid | bounded at 4096 | unbounded |
/// |---|---|---|---|
/// | 1024x1024 | 4096 | 0.923 ms | 0.950 ms |
/// | 2048x2048 | 16 384 | 4.083 ms | 4.090 ms |
///
/// At 2048x2048 the bound binds four-to-one and buys 0.2%, which is the noise
/// floor. The 1024x1024 row is the control: there the grid *is* 4096, so a
/// bound cannot change anything, and it duly read zero -- which is what says
/// the method can detect a no-op rather than merely measuring jitter. Measured
/// by interleaved A/B on an RTX 4070 Laptop; `resample_bench` prints the table.
///
/// The bound was reverted along with the grid-stride loops it required: a loop
/// that exists to support a bound which does not help is overhead with no
/// return, and it costs the compiler the assumption that each thread owns
/// exactly one sample.
fn launch_config(total: u32) -> cudarc::driver::LaunchConfig {
    cudarc::driver::LaunchConfig {
        grid_dim: (total.div_ceil(BLOCK).max(1), 1, 1),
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

    /// A deterministic image with content at every scale, so the filter is
    /// exercised where it is worst rather than where it is easy.
    fn speckle(w: usize, h: usize, seed: u32) -> Vec<f32> {
        let mut state = seed | 1;
        let mut out = Vec::with_capacity(w * h);
        for _ in 0..w * h {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            out.push((state >> 8) as f32 / 16_777_216.0 * 255.0);
        }
        out
    }

    /// Open a prefilter, or `None` on a machine with no device.
    fn prefilter_or_skip() -> Option<GpuBsplinePrefilter> {
        match GpuBsplinePrefilter::new() {
            Ok(p) => Some(p),
            Err(e) if e.is_unavailable() => {
                eprintln!("skipping: {e}");
                None
            }
            Err(e) => panic!("opening the device failed: {e}"),
        }
    }

    /// The same 15-tap symmetric FIR in `f64`, written the obvious way.
    ///
    /// Not a third implementation to be maintained -- a *definition*. The host's
    /// blocked, rayon-parallel `f32` pass and the device's `f32` kernel are two
    /// approximations of this loop, and the only way to say "the device is
    /// right" rather than "the device equals the host" is to have the thing
    /// they are both approximating.
    ///
    /// `f64` because a `f32` reference would just be a third set of rounding
    /// errors with nothing to distinguish it. The taps themselves are `f32`
    /// (that is the shared definition) and are widened here; the arithmetic is
    /// not.
    fn reference_f64(image: &[f32], w: usize, h: usize) -> Vec<f64> {
        use hicorr_core::interp::bspline::BSPLINE_PREFILTER as B;
        use hicorr_core::interp::mirror_index;
        let widen = |v: f32| v as f64;
        let at = |r: usize, c: usize| widen(image[r * w + c]);

        // Pass 1 -- along x.
        let mut tmp = vec![0.0f64; w * h];
        for r in 0..h {
            for c in 0..w {
                let mut acc = widen(B[0]) * at(r, c);
                for (k, &bk) in B.iter().enumerate().skip(1) {
                    let a = mirror_index(c as i64 - k as i64, w as i64) as usize;
                    let d = mirror_index(c as i64 + k as i64, w as i64) as usize;
                    acc += widen(bk) * (at(r, a) + at(r, d));
                }
                tmp[r * w + c] = acc;
            }
        }
        // Pass 2 -- along y.
        let mut out = vec![0.0f64; w * h];
        for r in 0..h {
            for c in 0..w {
                let mut acc = widen(B[0]) * tmp[r * w + c];
                for (k, &bk) in B.iter().enumerate().skip(1) {
                    let a = mirror_index(r as i64 - k as i64, h as i64) as usize;
                    let d = mirror_index(r as i64 + k as i64, h as i64) as usize;
                    acc += widen(bk) * (tmp[a * w + c] + tmp[d * w + c]);
                }
                out[r * w + c] = acc;
            }
        }
        out
    }

    /// The worst `|actual - exact|`, and where it was.
    fn worst_error(actual: &[f32], exact: &[f64], w: usize) -> (f64, usize, usize) {
        let mut worst = 0.0f64;
        let mut at = (0usize, 0usize);
        for (i, (&a, &e)) in actual.iter().zip(exact).enumerate() {
            let err = (a as f64 - e).abs();
            if err > worst {
                worst = err;
                at = (i % w, i / w);
            }
        }
        (worst, at.0, at.1)
    }

    /// The device's control net must be the host's control net, sample for
    /// sample.
    ///
    /// # Why this is the test that matters
    ///
    /// Everything downstream reads this array.  A control net that is off by
    /// even a little is not a visible error: it is a slightly different
    /// interpolant, which is a slightly different intensity at every resampled
    /// sample, which is a displacement field that still looks entirely
    /// plausible.  The only way to catch it is to compare the arrays.
    ///
    /// Interpolating is a linear combination of these values with weights
    /// summing to one, so agreement here bounds the error in every intensity
    /// the refinement will ever read -- which is why there is no second test
    /// sampling the net.  It would be asserting a consequence.
    ///
    /// # Why the bound is against `f64` and not against the host
    ///
    /// The first version of this test compared the two `f32` implementations
    /// directly and normalised by the *local* coefficient.  That failed at
    /// `1.3e-5`, and the failure was in the test rather than in the kernel:
    ///
    /// * the error a `f32` filter makes is inherited from its **partial sums**,
    ///   which reach `|x| * sum|b|` ~ `2.4 * 255`, not from the value it
    ///   finally emits.  A speckle image puts a coefficient near zero often
    ///   enough that dividing by it reports a rounding error as a real one --
    ///   the sample that failed had `|e| = 1.18` and an absolute error of
    ///   `1.5e-5`, which is one ulp at the image's own scale of 255;
    /// * two `f32` implementations are *not* expected to agree bit-for-bit.
    ///   They accumulate in different orders, and the device's compiler
    ///   contracts `a*b + c` into an FMA while the host's does not.  Demanding
    ///   agreement below their rounding would be asserting a property of the
    ///   two compilers.
    ///
    /// So the comparison is against the exact result, the bound is stated in
    /// units of the image's own scale, and the host is measured the same way.
    /// A wrong tap, a transposed pair of passes or an edge that is not mirrored
    /// moves a coefficient by `O(|x|)`, which is four orders of magnitude above
    /// this bound; rounding does not.
    #[test]
    /// The device control net is the host's, bit for bit.
    ///
    /// # Why this is a bit-for-bit claim and not a tolerance
    ///
    /// The two are the same eight taps in the same order on the same `f32`
    /// values, so IEEE arithmetic makes them the same number -- *unless* the
    /// compiler is allowed to contract `acc + b * (x + y)` into a fused
    /// multiply-add. NVRTC does that by default, and the result differs from the
    /// host's by one rounding per tap: about `1e-6` of the image range after two
    /// passes.
    ///
    /// That is small, and it was small enough that the crate documented it as
    /// acceptable. It is not: a ZNCC sitting on `zncc_threshold` flips sides, so
    /// the device path reports a different valid count from the CPU path for the
    /// same images -- four percent of a 40 000-point stereo match. The kernels
    /// are therefore compiled with `--fmad=false` (see
    /// `GpuDevice::ieee_options`), and this test is what keeps that honest.
    #[test]
    fn the_device_control_net_is_the_host_one_bit_for_bit() {
        let Some(mut pre) = prefilter_or_skip() else {
            return;
        };
        for (w, h) in [(16usize, 16usize), (64, 48), (256, 129), (300, 300)] {
            let image = speckle(w, h, 0x51ED_2701 ^ (w as u32) << 16 ^ h as u32);
            let mut host =
                Bspline2D::new(Arc::new(Image2D::from_vec(w, h, image.clone()).unwrap()));
            host.prepare();

            pre.prepare(&image, w, h).unwrap();
            let mut device = vec![0.0f32; w * h];
            pre.download_coefficients(&mut device).unwrap();

            let mut differing = 0usize;
            let mut worst = 0.0f32;
            for (a, b) in device.iter().zip(host.coefficients()) {
                if a.to_bits() != b.to_bits() {
                    differing += 1;
                    worst = worst.max((a - b).abs());
                }
            }
            assert_eq!(
                differing, 0,
                "{w}x{h}: {differing} of {} coefficients differ (worst {worst:e}); \
                 the kernels are not being compiled with --fmad=false",
                w * h
            );
        }
    }

    fn the_device_control_net_matches_the_host_one() {
        let Some(mut pre) = prefilter_or_skip() else {
            return;
        };

        // Non-square sizes on purpose: a transposed pair of passes would agree
        // on a square image and disagree here.  16 is all edge (the mirroring
        // reaches seven samples in), 300 is almost all interior.
        for (w, h) in [(16, 16), (64, 48), (256, 129), (300, 300)] {
            let image = speckle(w, h, 0x9E37_79B9 ^ (w as u32) << 16 ^ h as u32);
            let scale = image.iter().fold(0.0f32, |m, &v| m.max(v.abs())) as f64;
            assert!(scale > 200.0, "the fixture should span the image range");

            let mut host =
                Bspline2D::new(Arc::new(Image2D::from_vec(w, h, image.clone()).unwrap()));
            host.prepare();

            pre.prepare(&image, w, h).unwrap();
            assert_eq!(pre.dims(), (w, h));
            let mut device = vec![0.0f32; w * h];
            pre.download_coefficients(&mut device).unwrap();

            let exact = reference_f64(&image, w, h);
            let (device_err, dx, dy) = worst_error(&device, &exact, w);
            let (host_err, hx, hy) = worst_error(host.coefficients(), &exact, w);

            // A worst-case bound, derived rather than tuned.  The filter's
            // partial sums are bounded by `|x| * (|b0| + 2*sum|b_k|)` = 3.0 x
            // the image scale, so each of the eight accumulations in a pass
            // rounds by at most `eps * 1.5 * scale`; the second pass adds its
            // own eight and amplifies the first pass's by the filter's
            // absolute gain of 2.36.  That multiplies out to about
            // `40 * eps * scale`, which is what the assertion uses.  The
            // measured errors are ~9 * eps * scale -- a quarter of the bound,
            // which is where a random walk of roundings belongs against its
            // worst case.
            //
            // The margin over the *measured* error is deliberate, and it still
            // leaves two orders of magnitude of headroom for the failures this
            // test exists to catch: dropping even the smallest tap moves a
            // coefficient by ~0.09, and reading an unmirrored edge sample by
            // about the same -- some seventy times the bound.
            let tol = 40.0 * f32::EPSILON as f64 * scale;
            eprintln!(
                "{w}x{h}: device {:.3e} at ({dx}, {dy})  host {:.3e} at ({hx}, {hy})  \
                 tol {tol:.3e}  (both vs the f64 filter)",
                device_err, host_err
            );
            assert!(
                host_err <= tol,
                "{w}x{h}: the *host* filter is {host_err:.3e} from the exact one at \
                 ({hx}, {hy}), which is past the rounding bound {tol:.3e} -- the \
                 reference is wrong, so the comparison below would mean nothing"
            );
            assert!(
                device_err <= tol,
                "{w}x{h}: the device's control net is {device_err:.3e} from the exact \
                 one at ({dx}, {dy}), past the rounding bound {tol:.3e} -- a wrong tap, \
                 a transposed pass, or an edge that is not mirrored"
            );

            // And the two must not differ by more than their own rounding, which
            // is the property the rest of the crate relies on.
            let mut worst = 0.0f32;
            for (&d, &e) in device.iter().zip(host.coefficients()) {
                worst = worst.max((d - e).abs());
            }
            eprintln!("{w}x{h}: worst |device - host| {worst:.3e}");
            assert!(
                worst as f64 <= 2.0 * tol,
                "{w}x{h}: the device and the host differ by {worst:.3e}, more than the \
                 {:.3e} their own rounding can account for",
                2.0 * tol
            );
        }
    }

    /// A second frame must reuse the buffers rather than allocate.
    ///
    /// Asserted through the buffer lengths rather than a clock, because a
    /// timing test would pass on an idle machine whether or not the reuse
    /// happened.  This is the whole reason the scratch lives in the struct.
    #[test]
    fn preparing_twice_reuses_the_same_buffers() {
        let Some(mut pre) = prefilter_or_skip() else {
            return;
        };
        let (w, h) = (128usize, 128usize);
        pre.prepare(&speckle(w, h, 7), w, h).unwrap();
        let first = pre.coefficients().len();

        pre.prepare(&speckle(w, h, 11), w, h).unwrap();
        assert_eq!(
            pre.coefficients().len(),
            first,
            "the second frame reallocated the control net"
        );

        // And a larger frame does grow, rather than writing out of bounds.
        let (w2, h2) = (256usize, 200usize);
        pre.prepare(&speckle(w2, h2, 13), w2, h2).unwrap();
        assert!(pre.coefficients().len() >= w2 * h2);
        assert_eq!(pre.dims(), (w2, h2));
    }

    /// A source that is too short, a destination that is too small, or an empty
    /// image must be refused rather than read past.
    #[test]
    fn a_short_buffer_is_refused() {
        let Some(mut pre) = prefilter_or_skip() else {
            return;
        };
        let err = pre.prepare(&[0.0f32; 100], 16, 16).unwrap_err().to_string();
        assert!(err.contains("256"), "should name the shortfall: {err}");

        let err = pre.prepare(&[], 0, 16).unwrap_err().to_string();
        assert!(err.contains("non-empty"), "{err}");

        // The caller-owned-buffer path, with buffers of the caller's own.
        let stream = Arc::clone(pre.device.stream());
        let mut small = stream.alloc_zeros::<f32>(10).unwrap();
        let err = pre
            .compute_into(&speckle(16, 16, 3), &mut small, 16, 16)
            .unwrap_err()
            .to_string();
        assert!(err.contains("holds only 10"), "{err}");

        // And it does not fire when the destination is big enough.
        let mut big = stream.alloc_zeros::<f32>(256).unwrap();
        pre.compute_into(&speckle(16, 16, 3), &mut big, 16, 16)
            .unwrap();

        // `compute_into` writes to the caller's buffer, so it must not claim to
        // hold a control net: `dims` and `coefficients` describe `prepare`, and
        // a size recorded here without the data would let a later
        // `download_coefficients` read a different image's net.
        assert_eq!(
            pre.dims(),
            (0, 0),
            "compute_into must not make this object look like it holds a net"
        );
        let err = pre
            .download_coefficients(&mut vec![0.0f32; 256])
            .unwrap_err()
            .to_string();
        assert!(err.contains("no control net"), "{err}");
    }

    /// The kernel source must carry the CPU's taps, not a copy of them.
    ///
    /// This is the drift guard. The numbers in the CUDA source are formatted
    /// from `BSPLINE_PREFILTER`; if that ever stops being true, the device
    /// silently begins solving a different interpolation problem, and the test
    /// above would start failing with no indication of why.
    #[test]
    fn the_kernel_source_carries_the_cpu_taps() {
        let src = crate::kernels::bspline_prefilter();
        for tap in hicorr_core::interp::bspline::BSPLINE_PREFILTER {
            let text = format!("{tap:.9e}f");
            assert!(
                src.contains(&text),
                "the kernel source is missing the tap {text}"
            );
        }
    }
}
