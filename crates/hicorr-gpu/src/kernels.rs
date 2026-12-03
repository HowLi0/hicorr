//! The CUDA sources, compiled by NVRTC on first use.
//!
//! Keeping the kernels as string literals rather than a `build.rs` + `nvcc`
//! pipeline is what lets this crate build on a machine with no CUDA toolkit.
//! The cost is one NVRTC compilation per process, measured in milliseconds, and
//! it buys a build that cannot fail because of a missing compiler.
//!
//! Every kernel here has a CPU counterpart in `hicorr-core` or `hicorr-dic`,
//! and the tests in `resample.rs` compare them directly. A kernel that does not
//! match its CPU twin is a bug in the kernel, not an acceptable numerical
//! difference -- the whole point of an accelerator is that the answer does not
//! change when you turn it on.

/// The affine-lattice cubic B-spline resampler.
///
/// # Layout
///
/// `grid` holds six floats per POI rather than a coordinate per sample. For a
/// 33x33 subset that is 24 bytes instead of 8.7 KiB, and it is the difference
/// between a host-to-device transfer of 240 KiB and one of 87 MiB for a
/// 10 000-POI iteration.
///
/// # Thread mapping
///
/// Thread `t` handles sample `t % (nx*ny)` of active POI `t / (nx*ny)`. Within a
/// row, consecutive threads sample consecutive columns, whose coordinates differ
/// by `du.0 ~ 1`, so their coefficient reads land in consecutive addresses and
/// the loads coalesce.
///
/// # Bounds
///
/// A sample needs `floor(x)` in `[1, width-3]` to have all four taps inside the
/// coefficient array. Out-of-range samples write `-1` and raise the POI's
/// status flag, because the caller's contract is per-*subset*, not per-sample:
/// one bad sample invalidates the whole subset, exactly as on the CPU.
///
/// # The frozen mask
///
/// `frozen` is one int per POI, and a non-zero entry means "this POI is
/// finished; leave its subset alone". The batched IC-GN driver passes its
/// device state array here, which is what makes a fixed iteration cap cheap: a
/// POI that converged at iteration two stops costing 1089 samples per iteration
/// for the remaining eighteen.
///
/// The alternative -- compacting `active` to the unfinished POIs -- needs the
/// count back on the host to size the launch, which is a synchronising readback
/// per iteration and the reason the cap was fixed in the first place. A mask
/// read costs one load per thread, and the whole warp shares the POI, so the
/// branch is warp-uniform.
///
/// The mask is read, never written, so the standalone `GpuResampler::launch`
/// path passes an all-zero buffer and this kernel behaves exactly as it did
/// before the parameter existed.
pub const RESAMPLE: &str = r#"
// The four cubic B-spline weights for a fractional coordinate in [0, 1).
// Written to match `hicorr_core::interp::cubic_bspline_basis` term for term --
// the same nesting, the same constant -- so that the two agree to the last bit
// wherever the compiler does not reassociate.
__device__ __forceinline__ void basis4(float t, float* w) {
    const float SIXTH = 1.0f / 6.0f;
    const float t2 = t * t;
    const float t3 = t2 * t;
    w[0] = SIXTH * (1.0f - t * (3.0f - t * (3.0f - t)));
    w[1] = SIXTH * (4.0f - t2 * (6.0f - 3.0f * t));
    w[2] = SIXTH * (1.0f + t * (3.0f + t * (3.0f - 3.0f * t)));
    w[3] = SIXTH * t3;
}

extern "C" __global__ void resample_affine_batch(
    const float* __restrict__ coef,
    const int width,
    const int height,
    const float* __restrict__ grid,
    const int* __restrict__ active,
    float* __restrict__ out,
    int* __restrict__ status,
    const int* __restrict__ frozen,
    const int nx,
    const int ny,
    const int n_active)
{
    const int per = nx * ny;
    const int total = n_active * per;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x;
         t < total;
         t += gridDim.x * blockDim.x)
    {
        const int a = t / per;
        const int rem = t - a * per;
        const int c = rem % nx;
        const int r = rem / nx;
        const int poi = active[a];
        // Finished POIs keep the subset they were last sampled with. Nothing
        // reads it again: `icgn_step` is gated on the same mask, so the stale
        // values never reach a reduction.
        if (frozen[poi] != 0) continue;
        const float* g = grid + (long)poi * 6;

        // The *same association* as the host's `affine_simd`: it computes
        // `xs = x0 + r*dv` first and then `x = du*c + xs`, as one fused
        // multiply-add. Writing `x0 + c*du + r*dv` left-to-right is
        // mathematically identical and numerically different in the last bit,
        // which is enough to move `floor(x)` on a sample that sits a hair below
        // an integer -- and a different `floor` reads a different stencil.
        const float xs = g[0] + (float)r * g[4];
        const float ys = g[1] + (float)r * g[5];
        const float x = (float)c * g[2] + xs;
        const float y = (float)c * g[3] + ys;
        const float xf = floorf(x);
        const float yf = floorf(y);
        const int xi = (int)xf;
        const int yi = (int)yf;

        float* dst = out + (long)poi * per + rem;
        if (xi < 1 || yi < 1 || xi > width - 3 || yi > height - 3) {
            *dst = -1.0f;
            status[poi] = 1;
            continue;
        }

        float wx[4], wy[4];
        basis4(x - xf, wx);
        basis4(y - yf, wy);

        const float* p = coef + (long)(yi - 1) * width + (xi - 1);
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float* row = p + (long)j * width;
            const float row_sum =
                wx[0] * row[0] + wx[1] * row[1] + wx[2] * row[2] + wx[3] * row[3];
            s += wy[j] * row_sum;
        }
        *dst = s;
    }
}
"#;

/// Rebuild the affine lattices from the warp matrices, on the device.
///
/// This kernel exists for one reason: to keep the iteration loop free of host
/// round trips. `Icgn2D1` recomputes the lattice from the warp on the host every
/// iteration, which is correct and cheap there. Here it would mean downloading
/// nine floats per POI per iteration -- 2.4 MB for a 65 536-POI batch -- and
/// waiting for the transfer before the next launch could be issued, turning an
/// asynchronous pipeline into a synchronous one. Measured, that readback alone
/// costs more than the three kernels it feeds.
///
/// The arithmetic is `AffineGrid::from_warp_2d1`, term for term:
///
/// ```text
/// x0 = cx - rx*W[0] - ry*W[1] + W[2]     du = (W[0], W[3])
/// y0 = cy - rx*W[3] - ry*W[4] + W[5]     dv = (W[1], W[4])
/// ```
pub const ICGN_MAKE_GRIDS: &str = r#"
extern "C" __global__ void icgn_make_grids(
    const float* __restrict__ warp,
    const float* __restrict__ center,
    float* __restrict__ grid,
    const int* __restrict__ frozen,
    const float rx,
    const float ry,
    const int n_poi)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_poi) return;
    // A finished POI's warp is frozen, so its lattice is already the one this
    // would rebuild -- and the resampler is gated on the same mask, so leaving
    // the old lattice in place is not merely harmless, it is the same bytes.
    if (frozen[p] != 0) return;
    const float* w = warp + (long)p * 9;
    const float* c = center + (long)p * 2;
    float* g = grid + (long)p * 6;
    g[0] = c[0] - rx * w[0] - ry * w[1] + w[2];
    g[1] = c[1] - rx * w[3] - ry * w[4] + w[5];
    g[2] = w[0];
    g[3] = w[3];
    g[4] = w[1];
    g[5] = w[4];
}
"#;

/// The device-side helpers shared by `icgn_setup`: a warp reduction, a 6x6
/// Cholesky, and the inverse that follows from it.
///
/// `reduce22` is a warp-wide sum of 22 values held one per lane, leaving the
/// totals in lane zero. The count is a literal because `__shfl_down_sync` needs
/// one to unroll, and 22 is the setup kernel's accumulator count: the reference
/// sum plus the 21 distinct entries of the Hessian's lower triangle.
///
/// `chol6` and `inv_from_chol` mirror `hicorr_core::linalg`'s `cholesky` and
/// `inverse_from_cholesky` operation for operation, including the `1e-20` pivot
/// floor and the `mul_add` that becomes `fmaf`. Only the lower triangle of the
/// input is read, which is why the caller fills only that.
pub const ICGN_SETUP_HELPERS: &str = r#"
// A warp-wide sum of `n` values held one per lane, leaving the total in lane
// zero. `__shfl_down_sync` needs the count as a literal to unroll, hence the
// fixed 22.
__device__ __forceinline__ void reduce22(float* a) {
    #pragma unroll
    for (int k = 0; k < 22; ++k) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a[k] += __shfl_down_sync(0xffffffffu, a[k], o);
        }
    }
}

// Cholesky of a 6x6 symmetric matrix, mirroring `hicorr_core::linalg`.
///
// Only the lower triangle is read, which is why the caller fills only that.
// Returns 0 for a matrix that is not positive definite -- including one with a
// NaN, because `!(s > 1e-20f)` is true for NaN.
__device__ __forceinline__ int chol6(const float* a, float* l) {
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j <= i; ++j) {
            float s = a[i * 6 + j];
            for (int k = 0; k < j; ++k) s -= l[i * 6 + k] * l[j * 6 + k];
            if (i == j) {
                if (!(s > 1e-20f)) return 0;
                l[i * 6 + j] = sqrtf(s);
            } else {
                l[i * 6 + j] = s / l[j * 6 + j];
            }
        }
    }
    return 1;
}

// `H^-1` from its Cholesky factor, mirroring `inverse_from_cholesky`.
///
// `fmaf` where the CPU uses `mul_add`: same operation, same rounding.
__device__ __forceinline__ void inv_from_chol(const float* l, float* out) {
    float linv[36];
    #pragma unroll
    for (int i = 0; i < 36; ++i) linv[i] = 0.0f;
    for (int i = 0; i < 6; ++i) {
        linv[i * 6 + i] = 1.0f / l[i * 6 + i];
        for (int j = 0; j < i; ++j) {
            float s = 0.0f;
            for (int k = j; k < i; ++k) s = fmaf(l[i * 6 + k], linv[k * 6 + j], s);
            linv[i * 6 + j] = -s * linv[i * 6 + i];
        }
    }
    for (int i = 0; i < 6; ++i) {
        for (int j = i; j < 6; ++j) {
            float s = 0.0f;
            for (int k = j; k < 6; ++k) s = fmaf(linv[k * 6 + i], linv[k * 6 + j], s);
            out[i * 6 + j] = s;
            out[j * 6 + i] = s;
        }
    }
}
"#;

/// The per-POI setup, on the device: reference mean and norm, and the inverse
/// Hessian.
///
/// # Why this is a kernel and not a memcpy
///
/// The CPU's `Icgn2D1::prepare_batch` produces, per POI, the zero-meaned
/// reference subset (1089 floats for a 33x33), six steepest-descent planes
/// (6534) and the inverse Hessian (36). Uploading that is 30 KiB per POI, and
/// for a 3600-POI batch it measured 110 MB -- 29.5 ms of PCIe for a computation
/// the CPU does in less. Worse, `prepare_batch` is serial where `compute_all` is
/// parallel, so it cost 88 ms against the CPU's entire 66 ms run.
///
/// None of it needs to be transferred, because none of it is independent
/// information:
///
/// * The reference subset is a crop of the reference image, which the device
///   already has.
/// * The steepest-descent planes are `(gx, gy) x (1, x, y)` -- see `sd_2d1`.
///   Six planes of `gx*x` and friends are reproducible from two gradient
///   images with two multiplies, so they are never materialised at all.
/// * The Hessian is a Gram matrix of those planes, which is to say eighteen
///   monomial sums of `gx`, `gy`, `gx*gy` and `x`, `y` over the subset.
///
/// What survives per POI is 59 floats instead of 7635: a 130x reduction in
/// device memory, and the only thing uploaded is the two-float centre.
///
/// # One warp per POI
///
/// The reductions are 22 wide and a shuffle tree is five steps regardless of
/// how many samples there are; a block-wide tree would need shared memory and
/// a barrier for the same answer. Warp-per-POI also leaves occupancy to the
/// register file rather than to shared memory, which matters because this
/// kernel wants many POIs in flight to hide the image reads.
///
/// # Two passes, and why not one
///
/// The zero-mean norm needs the mean, so it is a second pass. The 21 Hessian
/// sums do not depend on the mean and are accumulated during the first. The
/// alternative -- one pass over `sum(x^2) - n*m^2` -- was rejected for the same
/// reason the CPU rejected it: it cancels catastrophically on a subset whose
/// mean is large against its contrast.
pub const ICGN_SETUP: &str = r#"
extern "C" __global__ void icgn_setup(
    const float* __restrict__ ref_img,
    const float* __restrict__ gx_img,
    const float* __restrict__ gy_img,
    const int width,
    const int height,
    const float* __restrict__ center,
    float* __restrict__ reject_zncc,
    float* __restrict__ ref_mean,
    float* __restrict__ ref_norm,
    float* __restrict__ inv_h,
    int* __restrict__ state,
    const int rx,
    const int ry,
    const int nx,
    const int ny,
    const int n_poi)
{
    const int lane = threadIdx.x & 31;
    const int poi = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (poi >= n_poi) return;
    if (lane == 0 && reject_zncc[poi] != 0.0f) {
        state[poi] = 3;
        return;
    }

    const float cx = center[2 * poi];
    const float cy = center[2 * poi + 1];
    // The same rejection rule the CPU applies, before it touches a pixel.
    if (cx - (float)rx < 0.0f || cy - (float)ry < 0.0f ||
        cx + (float)rx > (float)(width - 1) || cy + (float)ry > (float)(height - 1)) {
        if (lane == 0) {
            reject_zncc[poi] = -3.0f;
            state[poi] = 3;
        }
        return;
    }
    const int c0 = (int)(cx - (float)rx);
    const int r0 = (int)(cy - (float)ry);
    const int per = nx * ny;

    // acc[0] is the reference sum; acc[1..21] are the lower triangle of the
    // Hessian in row-major order, which is exactly the order the six planes
    // are paired in below.
    float acc[22];
    #pragma unroll
    for (int k = 0; k < 22; ++k) acc[k] = 0.0f;

    for (int r = 0; r < ny; ++r) {
        const int row = (r0 + r) * width + c0;
        const float y = (float)(r - ry);
        for (int c = lane; c < nx; c += 32) {
            const int o = row + c;
            const float vx = gx_img[o];
            const float vy = gy_img[o];
            const float x = (float)(c - rx);
            // The six steepest-descent planes, evaluated but not stored.
            const float d0 = vx, d1 = vx * x, d2 = vx * y;
            const float d3 = vy, d4 = vy * x, d5 = vy * y;
            acc[0] += ref_img[o];
            acc[1] += d0 * d0;  acc[2] += d0 * d1;  acc[3] += d0 * d2;
            acc[4] += d0 * d3;  acc[5] += d0 * d4;  acc[6] += d0 * d5;
            acc[7] += d1 * d1;  acc[8] += d1 * d2;  acc[9] += d1 * d3;
            acc[10] += d1 * d4; acc[11] += d1 * d5;
            acc[12] += d2 * d2; acc[13] += d2 * d3; acc[14] += d2 * d4;
            acc[15] += d2 * d5;
            acc[16] += d3 * d3; acc[17] += d3 * d4; acc[18] += d3 * d5;
            acc[19] += d4 * d4; acc[20] += d4 * d5;
            acc[21] += d5 * d5;
        }
    }
    reduce22(acc);
    const float mean = __shfl_sync(0xffffffffu, acc[0], 0) / (float)per;

    // The zero-mean norm, which needs the mean and so is a second pass.
    float q = 0.0f;
    for (int r = 0; r < ny; ++r) {
        const int row = (r0 + r) * width + c0;
        for (int c = lane; c < nx; c += 32) {
            const float d = ref_img[row + c] - mean;
            q += d * d;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_down_sync(0xffffffffu, q, o);

    if (lane != 0) return;
    const float norm = sqrtf(q);
    if (!(norm > 1e-12f)) {
        // A flat subset has no gradient direction to solve along. The CPU calls
        // this out-of-bounds, and so does this.
        reject_zncc[poi] = -3.0f;
        state[poi] = 3;
        return;
    }
    ref_mean[poi] = mean;
    ref_norm[poi] = norm;

    float h[36];
    #pragma unroll
    for (int i = 0; i < 36; ++i) h[i] = 0.0f;
    // The accumulators were filled column by column -- every pair against d0,
    // then every pair against d1, and so on -- while `h` is row-major. The two
    // orders are transposes of each other, so `j` has to be the outer loop.
    // Writing the natural `i` outside `j` scatters the matrix into something
    // that is not symmetric and whose Cholesky fails; that is exactly how this
    // was wrong the first time.
    int k = 1;
    for (int j = 0; j < 6; ++j) {
        for (int i = j; i < 6; ++i) h[i * 6 + j] = acc[k++];
    }

    float l[36];
    if (!chol6(h, l)) {
        // Not positive definite. The CPU falls back to Gauss-Jordan here; the
        // device reports the failure instead, and the caller can re-run the
        // handful of POIs concerned on the CPU. On speckle at any usable subset
        // size this branch is never taken -- it is the flat-or-degenerate case.
        reject_zncc[poi] = -5.0f;
        state[poi] = 3;
        return;
    }
    inv_from_chol(l, inv_h + (long)poi * 36);
    state[poi] = 0;
}
"#;

/// The IC-GN inner step: zero-mean the target subset, form the error, and
/// reduce it into the ZNSSD and the six steepest-descent projections.
///
/// # One warp per POI
///
/// Seven values come out, so the work is a reduction. A warp tree is five
/// shuffles with no shared memory and no barrier; a block tree is seven shared
/// levels plus two barriers per level, for the same answer. Measured on the
/// previous block-per-POI version, dropping the shared-memory traffic and the
/// barriers was worth more than the extra samples per lane costs.
///
/// # Three passes over the subset
///
/// The mean is needed before the zero-mean norm, which is needed before the
/// error. A one-pass formulation exists -- `sum((t-m)^2) = sum(t^2) - n*m^2` --
/// and is rejected: it loses precision exactly when it matters, on a subset
/// whose mean is large relative to its contrast, which is most of them. Three
/// passes over 4 KiB that is already in L1 is the cheaper mistake to make.
///
/// # Where the steepest-descent planes come from
///
/// They are read from the gradient images at the POI's own centre, not from a
/// stored plane. `sd_2d1` defines plane `k` of the six as `gx*x`, `gx*y`,
/// `gy*x`, `gy*y` and the two bare gradients, so `gx_img[o]` and `gy_img[o]`
/// are the only two values that need fetching -- four bytes each, coalesced
/// across the warp, instead of six planes of `n_poi*per` that had to be
/// transferred and resident.
///
/// # Reading the reference
///
/// `ref_img[o] - ref_mean[poi]` is the CPU's zero-meaned reference subset,
/// recomputed rather than stored. That costs one subtract per sample and saves
/// `n_poi*per` floats of device memory -- 245 MB at 56 169 POIs, which is the
/// difference between running and hitting `CUDA_ERROR_OUT_OF_MEMORY`.
pub const ICGN_STEP: &str = r#"
extern "C" __global__ void icgn_step(
    const float* __restrict__ tar,
    const float* __restrict__ ref_img,
    const float* __restrict__ gx_img,
    const float* __restrict__ gy_img,
    const float* __restrict__ ref_mean,
    const float* __restrict__ ref_norm,
    const float* __restrict__ center,
    const int* __restrict__ frozen,
    float* __restrict__ num,
    float* __restrict__ znssd,
    const int width,
    const int height,
    const int rx,
    const int ry,
    const int nx,
    const int ny,
    const int n_poi)
{
    const int lane = threadIdx.x & 31;
    const int poi = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (poi >= n_poi) return;
    // Leaving `znssd` at its last value rather than recomputing it is not just
    // cheaper, it is what the CPU reports. `Icgn2D1` breaks out of its loop
    // after the update but stores the ZNSSD from *before* it, so the answer is
    // evaluated one increment behind the deformation. Recomputing here -- which
    // is what running this kernel for a frozen POI does -- put the device one
    // increment ahead of the CPU instead. Skipping matches.
    //
    // The three gates are one decision, not three. This kernel would recompute
    // the same ZNSSD even ungated as long as `icgn_make_grids` and the
    // resampler stay gated, because `tar` would still hold the subset from the
    // converging iteration -- which is why disabling this gate alone changes
    // nothing and why the regression test has to remove all three to fail.
    if (frozen[poi] != 0) return;
    const int per = nx * ny;
    const float* t = tar + (long)poi * per;
    const float rmean = ref_mean[poi];
    const int c0 = (int)(center[2 * poi] - (float)rx);
    const int r0 = (int)(center[2 * poi + 1] - (float)ry);

    // --- pass 1: the mean of the target subset -----------------------------
    float s = 0.0f;
    for (int i = lane; i < per; i += 32) s += t[i];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    const float tmean = __shfl_sync(0xffffffffu, s, 0) / (float)per;

    // --- pass 2: its zero-mean norm, which fixes the scale ------------------
    float q = 0.0f;
    for (int i = lane; i < per; i += 32) {
        const float d = t[i] - tmean;
        q += d * d;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_down_sync(0xffffffffu, q, o);
    const float scale = ref_norm[poi] / sqrtf(__shfl_sync(0xffffffffu, q, 0));

    // --- pass 3: the error, and everything reduced from it ------------------
    // Seven accumulators, reduced together: one shuffle tree instead of seven
    // passes over the same data.
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f;
    for (int r = 0; r < ny; ++r) {
        const int row = (r0 + r) * width + c0;
        const int base = r * nx;
        const float y = (float)(r - ry);
        for (int c = lane; c < nx; c += 32) {
            const int o = row + c;
            const float e = (t[base + c] - tmean) * scale - (ref_img[o] - rmean);
            const float vx = gx_img[o];
            const float vy = gy_img[o];
            const float x = (float)(c - rx);
            a0 += e * e;
            a1 += vx * e;
            a2 += (vx * x) * e;
            a3 += (vx * y) * e;
            a4 += vy * e;
            a5 += (vy * x) * e;
            a6 += (vy * y) * e;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, o);
        a1 += __shfl_down_sync(0xffffffffu, a1, o);
        a2 += __shfl_down_sync(0xffffffffu, a2, o);
        a3 += __shfl_down_sync(0xffffffffu, a3, o);
        a4 += __shfl_down_sync(0xffffffffu, a4, o);
        a5 += __shfl_down_sync(0xffffffffu, a5, o);
        a6 += __shfl_down_sync(0xffffffffu, a6, o);
    }
    if (lane == 0) {
        const float rn = ref_norm[poi];
        znssd[poi] = a0 / (rn * rn);
        num[(long)poi * 6 + 0] = a1;
        num[(long)poi * 6 + 1] = a2;
        num[(long)poi * 6 + 2] = a3;
        num[(long)poi * 6 + 3] = a4;
        num[(long)poi * 6 + 4] = a5;
        num[(long)poi * 6 + 5] = a6;
    }
}
"#;

/// The IC-GN update: solve for the increment, compose it into the warp, and
/// decide whether the POI has converged.
///
/// One thread per POI, because the work is a 6x6 matrix-vector product and a
/// closed-form 2x2 inverse -- too little to parallelise, and every POI does it
/// independently.
///
/// A converged POI is *frozen* rather than removed from the launch. That is the
/// trade that removes the per-iteration host round trip: an active-list
/// compaction would need the device to report a count back to the host every
/// iteration, and that latency alone is several times the kernel. A frozen POI
/// costs one branch here, and because its increment is zero its warp stops
/// moving -- so the answer is the same either way.
///
/// This is the *only* kernel that was gated on `state` for most of the
/// project's life, which is what made the claim above misleading: a frozen POI
/// cost one branch in `icgn_update` and a full pass everywhere else. The other
/// three kernels now take the same mask. See the module note in `icgn.rs`.
pub const ICGN_UPDATE: &str = r#"
extern "C" __global__ void icgn_update(
    const float* __restrict__ num,
    const float* __restrict__ inv_h,
    float* __restrict__ warp,
    float* __restrict__ dp_norm,
    int* __restrict__ iteration,
    int* __restrict__ state,
    const float criterion,
    const int max_iterations,
    const float rx2,
    const float ry2,
    const int n_poi)
{
    const int poi = blockIdx.x * blockDim.x + threadIdx.x;
    if (poi >= n_poi) return;
    // 0 = still iterating, 1 = converged, 2 = the warp became singular.
    if (state[poi] != 0) return;

    const float* h = inv_h + (long)poi * 36;
    const float* nm = num + (long)poi * 6;
    float dp[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 6; ++j) acc += h[i * 6 + j] * nm[j];
        dp[i] = acc;
    }

    // The increment's warp matrix, from the same six-parameter convention the
    // host uses: [1+ux, uy, u; vx, 1+vy, v; 0, 0, 1].
    const float d0 = 1.0f + dp[1];
    const float d1 = dp[2];
    const float d2 = dp[0];
    const float d3 = dp[4];
    const float d4 = 1.0f + dp[5];
    const float d5 = dp[3];

    // compose_inverse, in closed form for an affine warp: dW = [A | t],
    // dW^-1 = [A^-1 | -A^-1 t].
    const float det = d0 * d4 - d1 * d3;
    if (fabsf(det) < 1e-20f || !isfinite(det)) {
        state[poi] = 2;
        return;
    }
    const float id = 1.0f / det;
    const float ia = d4 * id;
    const float ib = -d1 * id;
    const float ic = -d3 * id;
    const float ie = d0 * id;
    const float itx = -(ia * d2 + ib * d5);
    const float ity = -(ic * d2 + ie * d5);

    float* w = warp + (long)poi * 9;
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    const float w3 = w[3], w4 = w[4], w5 = w[5];
    w[0] = w0 * ia + w1 * ic;
    w[1] = w0 * ib + w1 * ie;
    w[2] = w0 * itx + w1 * ity + w2;
    w[3] = w3 * ia + w4 * ic;
    w[4] = w3 * ib + w4 * ie;
    w[5] = w3 * itx + w4 * ity + w5;

    // The increment's norm is measured in the subset's own units, so that the
    // convergence criterion means the same thing at every subset size.
    const float dn = sqrtf(
        dp[0] * dp[0] + dp[1] * dp[1] * rx2 + dp[2] * dp[2] * ry2 +
        dp[3] * dp[3] + dp[4] * dp[4] * rx2 + dp[5] * dp[5] * ry2);
    dp_norm[poi] = dn;

    const int it = iteration[poi] + 1;
    iteration[poi] = it;
    if (!(it < max_iterations && dn >= criterion)) state[poi] = 1;
}
"#;

/// Gather the two subsets FFT-CC correlates, zero-mean them, and report their
/// norms.
///
/// One block per POI, and the block does both subsets: they share the geometry
/// and the reduction shape, so splitting them into two launches would double the
/// launch count to save nothing.
///
/// # Layout
///
/// A subset is `ny` rows of `nx` contiguous values, index `r * nx + c`. That is
/// the same layout the image uses, so a row of the subset is one contiguous
/// load rather than a stride of `nx`, and it is also the layout the CPU's
/// `Fftcc2D` uses -- which matters, because the peak index is decoded as
/// `du = i % nx`, `dv = i / nx` and that reading is only correct in this
/// ordering.
///
/// # Why the centres arrive pre-truncated
///
/// The host passes four integers per POI: the reference centre and the
/// displaced centre, each already truncated. It would be smaller to pass the
/// location and the displacement and let the kernel add them, and it would be
/// wrong: the CPU computes `(location.x + initial.x) as i32`, which is not
/// `(location.x as i32) + (initial.x as i32)` when the location has a fractional
/// part. Since POI grids routinely sit on half-pixel coordinates, that is the
/// common case rather than the corner case, and the two subsets would be
/// offset by one pixel -- producing a displacement wrong by one, with a ZNCC
/// that still looks healthy.
///
/// # Padding
///
/// `n_poi` may be less than the number of blocks, because the batch is padded to
/// the cuFFT plan's size. A padded block writes zeros, which transform to zeros
/// and produce a result nobody reads.
pub const FFTCC_GATHER: &str = r#"
extern "C" __global__ void fftcc_gather(
    const float* __restrict__ ref_img,
    const float* __restrict__ tar_img,
    const int img_w,
    const int* __restrict__ loc,
    const int rx,
    const int ry,
    const int nx,
    const int ny,
    const int n_poi,
    float2* __restrict__ a,
    float2* __restrict__ b,
    float* __restrict__ ref_norm,
    float* __restrict__ tar_norm)
{
    extern __shared__ float smem[];
    const int poi = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int per = nx * ny;
    const long base = (long)poi * per;

    if (poi >= n_poi) {
        for (int i = tid; i < per; i += nt) {
            a[base + i] = make_float2(0.0f, 0.0f);
            b[base + i] = make_float2(0.0f, 0.0f);
        }
        // A non-zero norm keeps the discarded result finite rather than NaN.
        if (tid == 0) { ref_norm[poi] = 1.0f; tar_norm[poi] = 1.0f; }
        return;
    }

    const int cx = loc[4 * poi];
    const int cy = loc[4 * poi + 1];
    const int tx = loc[4 * poi + 2];
    const int ty = loc[4 * poi + 3];
    const int x0 = cx - rx;
    const int y0 = cy - ry;
    const int x1 = tx - rx;
    const int y1 = ty - ry;

    float s0 = 0.0f, s1 = 0.0f;
    for (int i = tid; i < per; i += nt) {
        const int r = i / nx;
        const int c = i - r * nx;
        const float vr = ref_img[(long)(y0 + r) * img_w + (x0 + c)];
        const float vt = tar_img[(long)(y1 + r) * img_w + (x1 + c)];
        a[base + i] = make_float2(vr, 0.0f);
        b[base + i] = make_float2(vt, 0.0f);
        s0 += vr;
        s1 += vt;
    }
    smem[tid] = s0;
    smem[nt + tid] = s1;
    __syncthreads();
    for (int st = nt >> 1; st > 0; st >>= 1) {
        if (tid < st) {
            smem[tid] += smem[tid + st];
            smem[nt + tid] += smem[nt + tid + st];
        }
        __syncthreads();
    }
    const float mean0 = smem[0] / (float)per;
    const float mean1 = smem[nt] / (float)per;
    // The barrier is load-bearing: the reads below go through global memory,
    // which the first loop wrote, so the write has to be ordered before them.
    __syncthreads();

    float q0 = 0.0f, q1 = 0.0f;
    for (int i = tid; i < per; i += nt) {
        const float d0 = a[base + i].x - mean0;
        const float d1 = b[base + i].x - mean1;
        a[base + i].x = d0;
        b[base + i].x = d1;
        q0 += d0 * d0;
        q1 += d1 * d1;
    }
    smem[tid] = q0;
    smem[nt + tid] = q1;
    __syncthreads();
    for (int st = nt >> 1; st > 0; st >>= 1) {
        if (tid < st) {
            smem[tid] += smem[tid + st];
            smem[nt + tid] += smem[nt + tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        ref_norm[poi] = sqrtf(smem[0]);
        tar_norm[poi] = sqrtf(smem[nt]);
    }
}
"#;

/// Multiply two spectra as `conj(a) * b`, elementwise.
///
/// `(ar - i ai)(br + i bi) = (ar*br + ai*bi) + i(ar*bi - ai*br)`, the same
/// expression as the CPU's `cross_spectrum`.
pub const FFTCC_CROSS: &str = r#"
extern "C" __global__ void fftcc_cross(
    const float2* __restrict__ a,
    const float2* __restrict__ b,
    float2* __restrict__ out,
    const long n)
{
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float2 x = a[i];
    const float2 y = b[i];
    out[i] = make_float2(x.x * y.x + x.y * y.y, x.x * y.y - x.y * y.x);
}
"#;

/// Find the correlation peak for each POI and turn it into a displacement.
///
/// # The reduction
///
/// The peak is a `(value, index)` pair, not a value, so the shared-memory tree
/// carries both. Ties go to the smaller index, which is what the CPU's strict
/// `>` comparison produces; without that tie-break a tie between two lanes
/// would resolve by thread id and the two implementations would disagree on a
/// flat peak for no visible reason.
///
/// # The starting value
///
/// `-2.0` and a strict `>`, exactly as the CPU's `argmax`. An all-negative
/// surface therefore reports index 0 with a value of `-2.0`. That is a quirk,
/// not a design, but it is the quirk the CPU has and the two paths have to
/// agree on it.
///
/// # The fold
///
/// The subset is even-sized with no centre pixel, so the cyclic surface's upper
/// half is the negative-lag half and a lag past `rx` is folded back by `nx`.
pub const FFTCC_ARGMAX: &str = r#"
extern "C" __global__ void fftcc_argmax(
    const float2* __restrict__ corr,
    const float* __restrict__ ref_norm,
    const float* __restrict__ tar_norm,
    const float* __restrict__ init,
    const int rx,
    const int ry,
    const int nx,
    const int ny,
    const int n_poi,
    float* __restrict__ out_u,
    float* __restrict__ out_v,
    float* __restrict__ out_zncc)
{
    extern __shared__ float smem[];
    const int poi = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int per = nx * ny;

    if (poi >= n_poi) return;

    const long base = (long)poi * per;
    float best = -2.0f;
    int best_i = 0;
    for (int i = tid; i < per; i += nt) {
        const float v = corr[base + i].x;
        if (v > best) { best = v; best_i = i; }
    }
    smem[tid] = best;
    smem[nt + tid] = (float)best_i;
    __syncthreads();
    for (int st = nt >> 1; st > 0; st >>= 1) {
        if (tid < st) {
            const float va = smem[tid], vb = smem[tid + st];
            const float ia = smem[nt + tid], ib = smem[nt + tid + st];
            if (vb > va || (vb == va && ib < ia)) {
                smem[tid] = vb;
                smem[nt + tid] = ib;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int peak = (int)smem[nt];
        const float value = smem[0];
        int du = peak % nx;
        int dv = peak / nx;
        if (du > rx) du -= nx;
        if (dv > ry) dv -= ny;
        out_u[poi] = (float)du + init[2 * poi];
        out_v[poi] = (float)dv + init[2 * poi + 1];
        const float denom = (float)per * ref_norm[poi] * tar_norm[poi];
        out_zncc[poi] = value / denom;
    }
}
"#;

/// The cubic B-spline prefilter that turns an image into its control net.
///
/// # Why this is generated rather than written out
///
/// The eight tap weights are formatted from
/// [`hicorr_core::interp::bspline::BSPLINE_PREFILTER`] -- the same constant the
/// CPU's `Bspline2D` filters with. Writing the numbers out a second time here
/// would be a second definition of the interpolant, and the two would agree
/// right up until someone retuned one of them, at which point the device and
/// the CPU would be solving *different problems* and every comparison between
/// them would be measuring that difference instead of the thing under test.
///
/// # What it computes
///
/// The control net `c` of a cubic B-spline interpolant, obtained by running the
/// image through the inverse of the B-spline autocorrelation sequence
/// `[1/6, 2/3, 1/6]`. That inverse is an IIR filter with a single real pole
/// `z = sqrt(3) - 2`, which decays fast enough that a symmetric 8-tap FIR is
/// exact to about `1e-5` -- and that is what the CPU does, so that is what this
/// does. The filter is separable: one pass along x, then one along y.
///
/// # Why the boundary handling is not special-cased
///
/// The CPU splits each line into an interior loop (branch-free) and two edge
/// loops that pay for mirroring. Here every sample goes through
/// `mirror_index`, which is the identity in the interior -- so the two produce
/// the same numbers without the kernel carrying two copies of the arithmetic.
/// The cost is a modulo per tap on a device where that is a few cycles.
pub fn bspline_prefilter() -> String {
    // Formatted with nine significant digits so the decimal text round-trips
    // through f32 exactly; a shorter form would silently round the taps and
    // make the device's filter a slightly different filter.
    let taps = hicorr_core::interp::bspline::BSPLINE_PREFILTER
        .iter()
        .map(|t| format!("{t:.9e}f"))
        .collect::<Vec<_>>()
        .join(", ");

    format!(
        r#"
__device__ __forceinline__ int mirror_index(int i, int n) {{
    if (n <= 1) return 0;
    const int period = 2 * n - 2;
    int k = i % period;
    if (k < 0) k += period;
    if (k >= n) k = period - k;
    return k;
}}

// Pass 1 -- along x. Thread `t` produces output sample `t`, reading the same
// row, so consecutive threads read consecutive addresses and the loads
// coalesce.
//
// One value per thread, and deliberately so: bounding this grid was tried and
// measured at no benefit (`resample_bench` has the numbers), so the kernel that
// would justify a grid-stride loop does not exist.
extern "C" __global__ void bspline_prefilter_x(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int width,
    const int height)
{{
    const float B[8] = {{ {taps} }};
    const int total = width * height;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int r = t / width;
    const int c = t - r * width;
    const float* row = src + (long)r * width;

    float acc = B[0] * row[c];
    #pragma unroll
    for (int k = 1; k < 8; ++k) {{
        const int a = mirror_index(c - k, width);
        const int d = mirror_index(c + k, width);
        acc += B[k] * (row[a] + row[d]);
    }}
    dst[t] = acc;
}}

// Pass 2 -- along y. Same thread mapping, so consecutive threads again read
// consecutive addresses; the fifteen contributing rows are far enough apart to
// be separate transactions, which is why the CPU version blocks its columns to
// keep them in L1. A device has no such concern: the loads coalesce per row.
extern "C" __global__ void bspline_prefilter_y(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int width,
    const int height)
{{
    const float B[8] = {{ {taps} }};
    const int total = width * height;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int r = t / width;
    const int c = t - r * width;

    float acc = B[0] * src[(long)r * width + c];
    #pragma unroll
    for (int k = 1; k < 8; ++k) {{
        const int a = mirror_index(r - k, height);
        const int d = mirror_index(r + k, height);
        acc += B[k] * (src[(long)a * width + c] + src[(long)d * width + c]);
    }}
    dst[t] = acc;
}}
"#
    )
}

/// Integer-offset ZNCC for every trial of every POI on an epipolar line.
///
/// # Why this is not the resampler
///
/// The epipolar search only has to decide *which integer offset* wins; the
/// sub-pixel answer comes from one IC-GN run on the winner. So every sample here
/// is a plain pixel read at an integer displacement -- no B-spline, no
/// coefficients, no interpolation error. That makes the kernel a gather and five
/// reductions, which is the cheapest shape of GPU work there is and the reason
/// the search batches so well.
///
/// # Thread mapping
///
/// One block per POI. Every trial of that POI reads the *same* reference subset,
/// so the block loads it into shared memory once and reuses it for all of them;
/// the alternative -- one block per (POI, trial) -- would re-read and re-sum the
/// reference thirteen times for a thirteen-trial search.
///
/// # Reduction
///
/// In `double`. The CPU twin accumulates in `f64` (`simd::zncc_window`), and a
/// 33x33 subset of 8-bit data sums to about `10^5`, where `f32` carries roughly
/// seven digits. Accumulating in `float` would move a ZNCC in the fifth decimal
/// place, which is enough to swap two trials whose scores differ by a thousandth
/// -- and the winner of that swap is the answer.
///
/// # Bounds
///
/// A trial whose subset would leave the image writes `-inf` and does not
/// poison its siblings: the caller filters on the score, so an out-of-range
/// trial simply never wins. That is the same contract the CPU search has, where
/// such a trial is dropped before it is scored at all.
///
/// # Why the offsets are per POI
///
/// The trials follow each point's own epipolar line: its direction, and which
/// axis it is walked along, both depend on the point. So `offsets` holds
/// `2 * pois * trials` entries rather than `2 * trials`, and a caller whose POIs
/// have different trial counts pads the short ones -- the driver only looks at
/// the entries its own POI actually produced.
pub const EPIPOLAR_ZNCC: &str = r#"
__device__ __forceinline__ double block_sum(double v, double* s) {
    const int n = blockDim.x;
    s[threadIdx.x] = v;
    __syncthreads();
    for (int stride = n >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    const double out = s[0];
    __syncthreads();
    return out;
}

extern "C" __global__ void epipolar_zncc(
    const float* __restrict__ ref,
    const float* __restrict__ tar,
    const int width,
    const int height,
    const float* __restrict__ centres,
    const int* __restrict__ offsets,
    const int trials,
    const int rx,
    const int ry,
    float* __restrict__ score,
    int* __restrict__ status)
{
    extern __shared__ double smem[];
    const int nthreads = blockDim.x;
    double* scratch = smem;
    float* sref = (float*)(smem + 5 * nthreads);

    const int poi = blockIdx.x;
    const int tid = threadIdx.x;
    const int nx = 2 * rx + 1;
    const int ny = 2 * ry + 1;
    const int n = nx * ny;

    const int ax = (int)centres[2 * poi];
    const int ay = (int)centres[2 * poi + 1];

    // The reference subset, loaded once and shared by every trial.
    for (int i = tid; i < n; i += nthreads) {
        const int j = i / nx;
        const int k = i - j * nx;
        sref[i] = ref[(ay - ry + j) * width + (ax - rx + k)];
    }
    __syncthreads();

    double sa = 0.0, saa = 0.0;
    for (int i = tid; i < n; i += nthreads) {
        const double v = (double)sref[i];
        sa += v;
        saa += v * v;
    }
    const double SA = block_sum(sa, scratch);
    const double SAA = block_sum(saa, scratch);
    const double dn = (double)n;

    for (int t = 0; t < trials; ++t) {
        // Per-POI offsets: the trial layout follows each POI's own epipolar
        // line, whose direction and integer walk differ from its neighbours'.
        const int dx = offsets[2 * (poi * trials + t)];
        const int dy = offsets[2 * (poi * trials + t) + 1];
        const int bx = ax + dx;
        const int by = ay + dy;
        const bool ok = (bx - rx >= 0) && (bx + rx < width) &&
                        (by - ry >= 0) && (by + ry < height);

        double sb = 0.0, sbb = 0.0, sab = 0.0;
        if (ok) {
            for (int i = tid; i < n; i += nthreads) {
                const int j = i / nx;
                const int k = i - j * nx;
                const double v = (double)tar[(by - ry + j) * width + (bx - rx + k)];
                const double u = (double)sref[i];
                sb += v;
                sbb += v * v;
                sab += u * v;
            }
        }
        const double SB = block_sum(sb, scratch);
        const double SBB = block_sum(sbb, scratch);
        const double SAB = block_sum(sab, scratch);

        if (tid == 0) {
            // `INFINITY` is a host <math.h> macro and NVRTC does not define it,
            // so the bit pattern is written out.
            float out = __int_as_float(0xff800000);
            if (ok) {
                const double covariance = SAB - SA * SB / dn;
                const double var_a = SAA - SA * SA / dn;
                const double var_b = SBB - SB * SB / dn;
                const double denominator = sqrt(var_a * var_b);
                if (isfinite(denominator) && denominator > 1e-12) {
                    out = (float)(covariance / denominator);
                }
            }
            score[poi * trials + t] = out;
        }
        __syncthreads();
    }

    if (tid == 0) status[poi] = 0;
}
"#;

/// The tricubic B-spline resampler for volumetric DIC.
///
/// # Why a separate kernel rather than a third dimension on the 2D one
///
/// The 2D kernel reads four coefficients per sample and this one reads
/// sixty-four, so the arithmetic-to-load ratio is sixteen times higher and the
/// shape of the work is different: the 2D kernel is bandwidth-bound and this one
/// is not. Sharing a kernel would mean sharing its thread mapping, and the 2D
/// mapping -- consecutive threads across a row -- coalesces 2D reads and would
/// scatter 3D ones.
///
/// # Layout
///
/// `grid` holds twelve floats per POI: the lattice origin and three basis
/// vectors, so a subset's coordinates are `x0 + k*du + l*dv + m*dw`. That is the
/// same trick the 2D kernel uses and for the same reason -- a 21x21x21 subset is
/// 9261 coordinates, which is 111 KiB per POI if written out.
///
/// # Thread mapping
///
/// Thread `t` handles sample `t % (nx*ny*nz)` of POI `t / (nx*ny*nz)`. Within a
/// POI, consecutive threads advance along `x`, whose coefficients are contiguous,
/// so the innermost three loads coalesce and the outer dimension is a constant
/// offset across the warp.
pub const RESAMPLE3D: &str = r#"
__device__ __forceinline__ void basis4_3d(float t, float* w) {
    const float SIXTH = 1.0f / 6.0f;
    const float t2 = t * t;
    const float t3 = t2 * t;
    w[0] = SIXTH * (1.0f - t * (3.0f - t * (3.0f - t)));
    w[1] = SIXTH * (4.0f - t2 * (6.0f - 3.0f * t));
    w[2] = SIXTH * (1.0f + t * (3.0f + t * (3.0f - 3.0f * t)));
    w[3] = SIXTH * t3;
}

extern "C" __global__ void resample3d_batch(
    const float* __restrict__ coef,
    const int width,
    const int height,
    const int depth,
    const float* __restrict__ grid,
    float* __restrict__ out,
    int* __restrict__ status,
    const int nx,
    const int ny,
    const int nz,
    const int n_pois)
{
    const int per = nx * ny * nz;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_pois * per) return;
    const int poi = t / per;
    const int s = t - poi * per;
    const int k = s % nx;
    const int l = (s / nx) % ny;
    const int m = s / (nx * ny);

    const float* g = grid + poi * 12;
    const float x = g[0] + (float)k * g[3] + (float)l * g[6] + (float)m * g[9];
    const float y = g[1] + (float)k * g[4] + (float)l * g[7] + (float)m * g[10];
    const float z = g[2] + (float)k * g[5] + (float)l * g[8] + (float)m * g[11];

    const float xf = floorf(x);
    const float yf = floorf(y);
    const float zf = floorf(z);
    const int xi = (int)xf;
    const int yi = (int)yf;
    const int zi = (int)zf;

    // A sample needs `xi-1 .. xi+2` inside the volume on every axis.
    const bool ok = (xi - 1 >= 0) && (xi + 2 < width) &&
                    (yi - 1 >= 0) && (yi + 2 < height) &&
                    (zi - 1 >= 0) && (zi + 2 < depth);
    if (!ok) {
        out[poi * per + s] = -1.0f;
        status[poi] = 1;
        return;
    }

    float wx[4], wy[4], wz[4];
    basis4_3d(x - xf, wx);
    basis4_3d(y - yf, wy);
    basis4_3d(z - zf, wz);

    const long slice = (long)width * height;
    float acc = 0.0f;
    for (int c = 0; c < 4; ++c) {
        const long zbase = (long)(zi - 1 + c) * slice;
        float sy = 0.0f;
        for (int b = 0; b < 4; ++b) {
            const long ybase = zbase + (long)(yi - 1 + b) * width + (xi - 1);
            float sx = 0.0f;
            for (int a = 0; a < 4; ++a) {
                sx += wx[a] * coef[ybase + a];
            }
            sy += wy[b] * sx;
        }
        acc += wz[c] * sy;
    }
    out[poi * per + s] = acc;
}
"#;

/// Invert small dense matrices, one thread per matrix.
///
/// # Why this is a kernel and not host code
///
/// Every solver in this crate needs an inverse of the same matrix it built on
/// the reference side: 6x6 for a first-order shape function, 12x12 for a
/// second-order one. IC-GN needs it **once** per POI, which is why the existing
/// kernel inlines it. IC-LM needs it **every iteration**, with a different
/// diagonal shift each time -- so it cannot be inlined into setup, and a host
/// round trip per iteration would cost more than the inverse itself.
///
/// # Method
///
/// Gauss-Jordan with partial pivoting on the augmented matrix `[A | I]`. For
/// `n <= 12` the working set is 288 floats, which lives in local memory; the
/// pivoting is what makes it usable on a normal matrix, since `A` is a Gram
/// matrix of image gradients and is only positive *semi*-definite -- a subset
/// with a straight edge in it has an exactly singular direction.
///
/// A singular matrix writes zeros and sets its flag, rather than dividing by a
/// pivot of zero: a caller that gets a zero inverse and no flag has no way to
/// tell "singular" from "the answer happens to be zero".
pub const INVERT_SQUARE: &str = r#"
extern "C" __global__ void invert_square(
    const float* __restrict__ input,
    float* __restrict__ output,
    int* __restrict__ singular,
    const int n,
    const int batch)
{
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;
    const float* a = input + (long)b * n * n;
    float* out = output + (long)b * n * n;

    float m[12][24];
    float scale = 0.0f;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            m[i][j] = a[i * n + j];
            scale = fmaxf(scale, fabsf(m[i][j]));
        }
        for (int j = 0; j < n; ++j) m[i][n + j] = (i == j) ? 1.0f : 0.0f;
    }
    // "Singular" has to be relative to the matrix's own scale. A Gram matrix of
    // image gradients runs to ~1e6 for a strong texture and ~1e-2 for a weak
    // one, so an absolute threshold either rejects every weak subset or accepts
    // every rank-deficient one. `1e-7 * scale` is f32's resolution at that
    // scale: below it the pivot carries no information, which is what singular
    // means numerically.
    const float pivot_floor = 1e-7f * scale;

    for (int col = 0; col < n; ++col) {
        // Partial pivoting: the largest magnitude in this column at or below the
        // diagonal. Without it a Gram matrix of image gradients -- which is
        // routinely ill-conditioned -- loses most of its digits.
        int pivot = col;
        float best = fabsf(m[col][col]);
        for (int r = col + 1; r < n; ++r) {
            const float v = fabsf(m[r][col]);
            if (v > best) { best = v; pivot = r; }
        }
        if (!(best > pivot_floor)) {
            singular[b] = 1;
            for (int i = 0; i < n * n; ++i) out[i] = 0.0f;
            return;
        }
        if (pivot != col) {
            for (int j = 0; j < 2 * n; ++j) {
                const float t = m[col][j];
                m[col][j] = m[pivot][j];
                m[pivot][j] = t;
            }
        }
        const float inv = 1.0f / m[col][col];
        for (int j = 0; j < 2 * n; ++j) m[col][j] *= inv;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            const float f = m[r][col];
            if (f == 0.0f) continue;
            for (int j = 0; j < 2 * n; ++j) m[r][j] -= f * m[col][j];
        }
    }

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) out[i * n + j] = m[i][n + j];
    }
}
"#;
