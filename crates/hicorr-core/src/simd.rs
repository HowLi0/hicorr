//! Low-level f32 kernels used by every hot loop in the library.
//!
//! Each kernel has a scalar implementation that LLVM auto-vectorises well and,
//! on `x86_64`, an AVX2 + FMA implementation selected once at runtime through a
//! cached feature probe.  Runtime dispatch (rather than `-C target-cpu=native`
//! alone) keeps the crate correct and portable while still reaching full speed
//! on any Haswell-or-newer CPU.

#![allow(clippy::missing_safety_doc)]

#[cfg(target_arch = "x86_64")]
mod dispatch {
    use core::sync::atomic::{AtomicU8, Ordering};

    const UNKNOWN: u8 = 0;
    const YES: u8 = 1;
    const NO: u8 = 2;

    static AVX2_FMA: AtomicU8 = AtomicU8::new(UNKNOWN);

    /// Cached probe for `avx2` + `fma`.
    #[inline(always)]
    pub fn has_avx2_fma() -> bool {
        match AVX2_FMA.load(Ordering::Relaxed) {
            YES => true,
            NO => false,
            _ => {
                let ok =
                    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
                AVX2_FMA.store(if ok { YES } else { NO }, Ordering::Relaxed);
                ok
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub use dispatch::has_avx2_fma;

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub const fn has_avx2_fma() -> bool {
    false
}

/// The name of the kernel backend actually in use on this machine.
///
/// Worth reporting in a log line or a health endpoint: a machine that silently
/// fell back to the scalar path is several times slower, and without this there
/// is nothing to compare against.
pub fn backend() -> &'static str {
    if has_avx2_fma() {
        "avx2+fma"
    } else {
        "scalar"
    }
}

// ---------------------------------------------------------------------------
// Scalar fallbacks -- written so that LLVM vectorises them on any target.
// ---------------------------------------------------------------------------

#[inline]
fn sum_scalar(a: &[f32]) -> f32 {
    // Four independent accumulators give the backend enough ILP to fill the
    // FMA pipeline even without explicit intrinsics.
    let mut acc = [0.0f32; 4];
    let chunks = a.len() / 4;
    for c in 0..chunks {
        let base = c * 4;
        acc[0] += a[base];
        acc[1] += a[base + 1];
        acc[2] += a[base + 2];
        acc[3] += a[base + 3];
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for &v in &a[chunks * 4..] {
        s += v;
    }
    s
}

#[inline]
fn sum_sq_scalar(a: &[f32]) -> f32 {
    let mut acc = [0.0f32; 4];
    let chunks = a.len() / 4;
    for c in 0..chunks {
        let base = c * 4;
        acc[0] = a[base].mul_add(a[base], acc[0]);
        acc[1] = a[base + 1].mul_add(a[base + 1], acc[1]);
        acc[2] = a[base + 2].mul_add(a[base + 2], acc[2]);
        acc[3] = a[base + 3].mul_add(a[base + 3], acc[3]);
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for &v in &a[chunks * 4..] {
        s = v.mul_add(v, s);
    }
    s
}

#[inline]
fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = [0.0f32; 4];
    let chunks = n / 4;
    for c in 0..chunks {
        let base = c * 4;
        acc[0] = a[base].mul_add(b[base], acc[0]);
        acc[1] = a[base + 1].mul_add(b[base + 1], acc[1]);
        acc[2] = a[base + 2].mul_add(b[base + 2], acc[2]);
        acc[3] = a[base + 3].mul_add(b[base + 3], acc[3]);
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for i in chunks * 4..n {
        s = a[i].mul_add(b[i], s);
    }
    s
}

// ---------------------------------------------------------------------------
// AVX2 + FMA
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sum_avx2(a: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let p = a.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(p.add(i)));
        acc1 = _mm256_add_ps(acc1, _mm256_loadu_ps(p.add(i + 8)));
        i += 16;
    }
    while i + 8 <= n {
        acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(p.add(i)));
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut s = ((tmp[0] + tmp[4]) + (tmp[1] + tmp[5])) + ((tmp[2] + tmp[6]) + (tmp[3] + tmp[7]));
    while i < n {
        s += *p.add(i);
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sum_sq_avx2(a: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let p = a.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let v0 = _mm256_loadu_ps(p.add(i));
        let v1 = _mm256_loadu_ps(p.add(i + 8));
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let v = _mm256_loadu_ps(p.add(i));
        acc0 = _mm256_fmadd_ps(v, v, acc0);
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut s = ((tmp[0] + tmp[4]) + (tmp[1] + tmp[5])) + ((tmp[2] + tmp[6]) + (tmp[3] + tmp[7]));
    while i < n {
        let v = *p.add(i);
        s = v.mul_add(v, s);
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
            acc1,
        );
        i += 16;
    }
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut s = ((tmp[0] + tmp[4]) + (tmp[1] + tmp[5])) + ((tmp[2] + tmp[6]) + (tmp[3] + tmp[7]));
    while i < n {
        s = (*pa.add(i)).mul_add(*pb.add(i), s);
        i += 1;
    }
    s
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Sum of all elements.
#[inline]
pub fn sum(a: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by the runtime feature probe.
            return unsafe { sum_avx2(a) };
        }
    }
    sum_scalar(a)
}

/// Sum of squared elements (`||a||^2`).
#[inline]
pub fn sum_sq(a: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by the runtime feature probe.
            return unsafe { sum_sq_avx2(a) };
        }
    }
    sum_sq_scalar(a)
}

/// Dot product of two slices (truncated to the shorter one).
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by the runtime feature probe.
            return unsafe { dot_avx2(a, b) };
        }
    }
    dot_scalar(a, b)
}

/// Horizontal sum of eight lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum8(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let mut t = [0.0f32; 8];
    _mm256_storeu_ps(t.as_mut_ptr(), v);
    ((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7]))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(alpha: f32, x: &[f32], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len().min(y.len());
    let (px, py) = (x.as_ptr(), y.as_mut_ptr());
    let a = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_fmadd_ps(a, _mm256_loadu_ps(px.add(i)), _mm256_loadu_ps(py.add(i)));
        _mm256_storeu_ps(py.add(i), v);
        i += 8;
    }
    while i < n {
        *py.add(i) = alpha.mul_add(*px.add(i), *py.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_assign_avx2(x: &[f32], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len().min(y.len());
    let (px, py) = (x.as_ptr(), y.as_mut_ptr());
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_add_ps(_mm256_loadu_ps(py.add(i)), _mm256_loadu_ps(px.add(i)));
        _mm256_storeu_ps(py.add(i), v);
        i += 8;
    }
    while i < n {
        *py.add(i) += *px.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scale_avx2(alpha: f32, y: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = y.len();
    let py = y.as_mut_ptr();
    let a = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 8 <= n {
        _mm256_storeu_ps(py.add(i), _mm256_mul_ps(_mm256_loadu_ps(py.add(i)), a));
        i += 8;
    }
    while i < n {
        *py.add(i) *= alpha;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scaled_diff_avx2(a: &[f32], s: f32, b: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len()).min(out.len());
    let (pa, pb, po) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
    let sv = _mm256_set1_ps(s);
    let mut i = 0usize;
    while i + 16 <= n {
        let va0 = _mm256_loadu_ps(pa.add(i));
        let vb0 = _mm256_loadu_ps(pb.add(i));
        let va1 = _mm256_loadu_ps(pa.add(i + 8));
        let vb1 = _mm256_loadu_ps(pb.add(i + 8));
        _mm256_storeu_ps(po.add(i), _mm256_fmsub_ps(va0, sv, vb0));
        _mm256_storeu_ps(po.add(i + 8), _mm256_fmsub_ps(va1, sv, vb1));
        i += 16;
    }
    while i + 8 <= n {
        let va = _mm256_loadu_ps(pa.add(i));
        let vb = _mm256_loadu_ps(pb.add(i));
        _mm256_storeu_ps(po.add(i), _mm256_fmsub_ps(va, sv, vb));
        i += 8;
    }
    while i < n {
        *po.add(i) = (*pa.add(i)).mul_add(s, -*pb.add(i));
        i += 1;
    }
}

/// `a[i] -= m` in place, returning `sum(a[i]^2)` over the centred values.
///
/// Fused: the subtract and the norm are one pass. The previous version walked
/// the slice three times (mean, subtract, sum of squares), which on a 41 x 41
/// subset is two extra passes per IC-GN iteration for no reason.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn zero_mean_avx2(a: &mut [f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let p = a.as_mut_ptr();
    let m_scalar = sum_avx2(a) / n as f32;
    let m = _mm256_set1_ps(m_scalar);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let v0 = _mm256_sub_ps(_mm256_loadu_ps(p.add(i)), m);
        let v1 = _mm256_sub_ps(_mm256_loadu_ps(p.add(i + 8)), m);
        _mm256_storeu_ps(p.add(i), v0);
        _mm256_storeu_ps(p.add(i + 8), v1);
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let v = _mm256_sub_ps(_mm256_loadu_ps(p.add(i)), m);
        _mm256_storeu_ps(p.add(i), v);
        acc0 = _mm256_fmadd_ps(v, v, acc0);
        i += 8;
    }
    let mut total = hsum8(_mm256_add_ps(acc0, acc1));
    while i < n {
        let v = *p.add(i) - m_scalar;
        *p.add(i) = v;
        total = v.mul_add(v, total);
        i += 1;
    }
    total
}

/// `y[i] += alpha * x[i]`
#[inline]
pub fn axpy(alpha: f32, x: &[f32], y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by the runtime feature probe; the lengths are
            // clamped inside.
            return unsafe { axpy_avx2(alpha, x, y) };
        }
    }
    let n = x.len().min(y.len());
    for i in 0..n {
        y[i] = alpha.mul_add(x[i], y[i]);
    }
}

/// `y[i] += x[i]`
#[inline]
pub fn add_assign(x: &[f32], y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by the runtime feature probe.
            return unsafe { add_assign_avx2(x, y) };
        }
    }
    let n = x.len().min(y.len());
    for i in 0..n {
        y[i] += x[i];
    }
}

/// `y[i] *= alpha`
#[inline]
pub fn scale(alpha: f32, y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by the runtime feature probe.
            return unsafe { scale_avx2(alpha, y) };
        }
    }
    for v in y.iter_mut() {
        *v *= alpha;
    }
}

// ---------------------------------------------------------------------------
// Windowed ZNCC -- the epipolar search's trial score
// ---------------------------------------------------------------------------

/// Zero-mean normalised cross-correlation of two same-shaped image windows.
///
/// `a` and `b` are image buffers with row strides `a_stride` / `b_stride`; the
/// window is `(2*rx+1) x (2*ry+1)` with its centre at `(ax, ay)` in `a` and
/// `(bx, by)` in `b`. The caller guarantees the window lies inside both.
///
/// # Why one function and not five slice sums
///
/// This is the stereo search's per-trial score. At the default search settings
/// it runs thirteen times per POI, and a 184 161-point reference match is 2.4
/// million windows of 1681 pixels: a per-row call would put a hundred million
/// calls in front of the arithmetic and give the vectoriser nothing to hold on
/// to. The row loop lives inside so the accumulators stay in registers.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn zncc_window(
    a: &[f32],
    a_stride: usize,
    ax: usize,
    ay: usize,
    b: &[f32],
    b_stride: usize,
    bx: usize,
    by: usize,
    rx: usize,
    ry: usize,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by the runtime feature probe; the window is
            // inside both buffers by contract.
            return unsafe {
                zncc_window_avx2(a, a_stride, ax, ay, b, b_stride, bx, by, rx, ry)
            };
        }
    }
    zncc_window_scalar(a, a_stride, ax, ay, b, b_stride, bx, by, rx, ry)
}

#[allow(clippy::too_many_arguments)]
fn zncc_window_scalar(
    a: &[f32],
    a_stride: usize,
    ax: usize,
    ay: usize,
    b: &[f32],
    b_stride: usize,
    bx: usize,
    by: usize,
    rx: usize,
    ry: usize,
) -> f32 {
    let width = 2 * rx + 1;
    let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for j in 0..=2 * ry {
        let ra = &a[(ay + j - ry) * a_stride + (ax - rx)..][..width];
        let rb = &b[(by + j - ry) * b_stride + (bx - rx)..][..width];
        for (&x, &y) in ra.iter().zip(rb) {
            let (x, y) = (x as f64, y as f64);
            sa += x;
            sb += y;
            saa += x * x;
            sbb += y * y;
            sab += x * y;
        }
    }
    finish_zncc(sa, sb, saa, sbb, sab, width * (2 * ry + 1))
}

#[inline]
fn finish_zncc(sa: f64, sb: f64, saa: f64, sbb: f64, sab: f64, n: usize) -> f32 {
    let n = n as f64;
    let covariance = sab - sa * sb / n;
    let var_a = saa - sa * sa / n;
    let var_b = sbb - sb * sb / n;
    let denominator = (var_a * var_b).sqrt();
    if !denominator.is_finite() || denominator <= 1e-12 {
        f32::NEG_INFINITY
    } else {
        (covariance / denominator) as f32
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn zncc_window_avx2(
    a: &[f32],
    a_stride: usize,
    ax: usize,
    ay: usize,
    b: &[f32],
    b_stride: usize,
    bx: usize,
    by: usize,
    rx: usize,
    ry: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let width = 2 * rx + 1;
    let (mut sa, mut sb) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (mut saa, mut sbb, mut sab) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    // The tail of each row is one or two elements at width 41; carrying it in
    // f64 keeps the final reduction from depending on how the row divides.
    let (mut ta, mut tb, mut taa, mut tbb, mut tab) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for j in 0..=2 * ry {
        let ra = a[(ay + j - ry) * a_stride + (ax - rx)..].as_ptr();
        let rb = b[(by + j - ry) * b_stride + (bx - rx)..].as_ptr();
        let mut i = 0usize;
        while i + 16 <= width {
            let a0 = _mm256_loadu_ps(ra.add(i));
            let b0 = _mm256_loadu_ps(rb.add(i));
            let a1 = _mm256_loadu_ps(ra.add(i + 8));
            let b1 = _mm256_loadu_ps(rb.add(i + 8));
            sa = _mm256_add_ps(sa, _mm256_add_ps(a0, a1));
            sb = _mm256_add_ps(sb, _mm256_add_ps(b0, b1));
            saa = _mm256_fmadd_ps(a0, a0, _mm256_fmadd_ps(a1, a1, saa));
            sbb = _mm256_fmadd_ps(b0, b0, _mm256_fmadd_ps(b1, b1, sbb));
            sab = _mm256_fmadd_ps(a0, b0, _mm256_fmadd_ps(a1, b1, sab));
            i += 16;
        }
        while i + 8 <= width {
            let a0 = _mm256_loadu_ps(ra.add(i));
            let b0 = _mm256_loadu_ps(rb.add(i));
            sa = _mm256_add_ps(sa, a0);
            sb = _mm256_add_ps(sb, b0);
            saa = _mm256_fmadd_ps(a0, a0, saa);
            sbb = _mm256_fmadd_ps(b0, b0, sbb);
            sab = _mm256_fmadd_ps(a0, b0, sab);
            i += 8;
        }
        while i < width {
            let x = *ra.add(i) as f64;
            let y = *rb.add(i) as f64;
            ta += x;
            tb += y;
            taa += x * x;
            tbb += y * y;
            tab += x * y;
            i += 1;
        }
    }
    finish_zncc(
        hsum8(sa) as f64 + ta,
        hsum8(sb) as f64 + tb,
        hsum8(saa) as f64 + taa,
        hsum8(sbb) as f64 + tbb,
        hsum8(sab) as f64 + tab,
        width * (2 * ry + 1),
    )
}

/// Arithmetic mean.
#[inline]
pub fn mean(a: &[f32]) -> f32 {
    if a.is_empty() {
        0.0
    } else {
        sum(a) / a.len() as f32
    }
}

/// Statistics of a slice in a single pass over the data.
///
/// `mean`, the zero-mean L2 norm and the raw L2 norm are produced together so
/// the memory traffic is paid once.
#[derive(Debug, Clone, Copy, Default)]
pub struct Moments {
    pub mean: f32,
    /// `sqrt(sum((x - mean)^2))`
    pub norm: f32,
    /// `sum(x)`
    pub sum: f32,
    /// `sum(x^2)`
    pub sum_sq: f32,
    pub min: f32,
    pub max: f32,
}

/// Compute [`Moments`] for a slice.
#[inline]
pub fn moments(a: &[f32]) -> Moments {
    if a.is_empty() {
        return Moments::default();
    }
    let n = a.len() as f32;
    let mut s = 0.0f64;
    let mut s2 = 0.0f64;
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in a {
        s += v as f64;
        s2 += (v as f64) * (v as f64);
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    let mean = (s / n as f64) as f32;
    // sum((x-m)^2) = sum(x^2) - n*m^2, evaluated in f64 for stability.
    let var = (s2 - n as f64 * (mean as f64) * (mean as f64)).max(0.0);
    Moments {
        mean,
        norm: var.sqrt() as f32,
        sum: s as f32,
        sum_sq: s2 as f32,
        min: lo,
        max: hi,
    }
}

/// Element-wise `out[i] = a[i] * s - b[i]` (the IC-GN error image).
#[inline]
pub fn scaled_diff(a: &[f32], s: f32, b: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by the runtime feature probe.
            return unsafe { scaled_diff_avx2(a, s, b, out) };
        }
    }
    let n = a.len().min(b.len()).min(out.len());
    for i in 0..n {
        out[i] = a[i].mul_add(s, -b[i]);
    }
}

/// `out[i] = a[i] - m` applied in place, returning the L2 norm of the result.
///
/// This is `Subset::zeroMeanNorm` fused into one pass: the subtract and the sum
/// of squares share a walk over the data, where the scalar version made three.
#[inline]
pub fn zero_mean_in_place(a: &mut [f32]) -> f32 {
    if a.is_empty() {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: guarded by the runtime feature probe.
            return unsafe { zero_mean_avx2(a) }.sqrt();
        }
    }
    let m = mean(a);
    for v in a.iter_mut() {
        *v -= m;
    }
    sum_sq(a).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 37 % 101) as f32) * 0.25 - 12.5)
            .collect()
    }

    #[test]
    fn kernels_match_naive() {
        for n in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 64, 100, 1000] {
            let a = data(n);
            let b = data(n + 3);
            let b = &b[..n];
            let naive_sum: f32 = a.iter().sum();
            let naive_sq: f32 = a.iter().map(|v| v * v).sum();
            let naive_dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            assert!((sum(&a) - naive_sum).abs() <= 1e-3 * naive_sum.abs().max(1.0));
            assert!((sum_sq(&a) - naive_sq).abs() <= 1e-3 * naive_sq.abs().max(1.0));
            assert!((dot(&a, b) - naive_dot).abs() <= 1e-3 * naive_dot.abs().max(1.0));
        }
    }

    #[test]
    fn moments_are_stable() {
        let a = vec![10_000.0f32, 10_001.0, 10_002.0, 10_003.0];
        let m = moments(&a);
        assert!((m.mean - 10_001.5).abs() < 1e-2);
        // true zero-mean norm of [1, 1, 1, 1] shifted is sqrt(4 * 1.25) = 2.236
        assert!((m.norm - 5.0f32.sqrt()).abs() < 1e-3, "norm = {}", m.norm);
        assert_eq!(m.min, 10_000.0);
        assert_eq!(m.max, 10_003.0);
    }

    /// The vectorised window score must agree with the scalar one.
    ///
    /// It decides which epipolar trial wins, so a disagreement is not a rounding
    /// difference -- it is a different match.
    #[test]
    fn windowed_zncc_matches_the_scalar_path() {
        let width = 37usize;
        let height = 29usize;
        let mut a = vec![0.0f32; width * height];
        let mut b = vec![0.0f32; width * height];
        for i in 0..a.len() {
            a[i] = ((i * 37 % 251) as f32) * 0.9 - 40.0;
            b[i] = ((i * 53 % 241) as f32) * 0.8 - 30.0;
        }
        for &(rx, ry) in &[(4usize, 4usize), (8, 5), (12, 12)] {
            for &(ax, ay, bx, by) in &[
                (18usize, 14usize, 18usize, 14usize),
                (18, 14, 19, 13),
                (20, 15, 16, 16),
            ] {
                let want = zncc_window_scalar(
                    &a, width, ax, ay, &b, width, bx, by, rx, ry,
                );
                let got = zncc_window(&a, width, ax, ay, &b, width, bx, by, rx, ry);
                assert!(
                    (got - want).abs() < 2e-5,
                    "rx {rx} ry {ry} at ({ax},{ay})/({bx},{by}): {got} vs {want}"
                );
            }
        }
    }

    /// A window compared with itself is 1, and a flat window has no correlation
    /// to report.
    #[test]
    fn windowed_zncc_degenerates_honestly() {
        let width = 16usize;
        let a: Vec<f32> = (0..width * width).map(|i| (i % 17) as f32).collect();
        assert!((zncc_window(&a, width, 8, 8, &a, width, 8, 8, 3, 3) - 1.0).abs() < 1e-5);
        let flat = vec![7.0f32; width * width];
        assert!(zncc_window(&flat, width, 8, 8, &a, width, 8, 8, 3, 3).is_infinite());
    }

    #[test]
    fn zero_mean_norm_is_exact_for_constant() {
        let mut a = vec![7.5f32; 16];
        assert_eq!(zero_mean_in_place(&mut a), 0.0);
    }
}
