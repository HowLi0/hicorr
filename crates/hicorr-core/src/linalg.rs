//! Small, fixed-size linear algebra written by hand.
//!
//! The DIC inner loop inverts a 6x6 (or 12x12) symmetric positive-definite
//! Hessian once per POI and multiplies it by a right-hand side every iteration.
//! Generic matrix libraries cannot beat a fully unrolled Cholesky here, and
//! avoiding the dependency keeps the crate usable from WASM without pulling in
//! a linear-algebra stack.

/// Size of the 1st-order 2D shape vector.
pub const N2D1: usize = 6;
/// Size of the 2nd-order 2D shape vector.
pub const N2D2: usize = 12;
/// Size of the 1st-order 3D shape vector.
pub const N3D1: usize = 12;

/// Side length of a square matrix stored in `N` elements.
#[inline(always)]
pub const fn side<const N: usize>() -> usize {
    let mut n = 0;
    while n * n < N {
        n += 1;
    }
    n
}

/// Multiply a row-major `n x n` matrix by a length-`n` vector.
#[inline]
pub fn mat_vec<const N: usize>(m: &[f32; N], v: &[f32]) -> [f32; N] {
    let n = side::<N>();
    debug_assert_eq!(n * n, N);
    let mut out = [0.0f32; N];
    for i in 0..n {
        let mut acc = 0.0f32;
        for j in 0..n {
            acc = m[i * n + j].mul_add(v[j], acc);
        }
        out[i] = acc;
    }
    out
}

/// `out = m * v` for a row-major `n x n` matrix and a length-`n` vector.
///
/// Separate from [`mat_vec`] because the correlation increment is only `n`
/// values long, not `n * n` -- `mat_vec` returns the full square array so that
/// it can be used for the homogeneous 3x3 and 4x4 warp matrices, which is the
/// wrong shape here.  This is the last thing every IC-GN / IC-LM / NR iteration
/// does; at `n = 6` or `12` it unrolls into a straight run of FMAs.
#[inline]
pub fn mat_vec_square(n: usize, m: &[f32], v: &[f32], out: &mut [f32]) {
    debug_assert!(m.len() >= n * n && v.len() >= n && out.len() >= n);
    for i in 0..n {
        let row = &m[i * n..i * n + n];
        let mut acc = 0.0f32;
        for j in 0..n {
            acc = row[j].mul_add(v[j], acc);
        }
        out[i] = acc;
    }
}

/// Row-major `n x n` matrix product `a * b`.
#[inline]
pub fn mat_mul<const N: usize>(a: &[f32; N], b: &[f32; N]) -> [f32; N] {
    let n = side::<N>();
    let mut out = [0.0f32; N];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..n {
                out[i * n + j] = aik.mul_add(b[k * n + j], out[i * n + j]);
            }
        }
    }
    out
}

/// Invert a row-major `n x n` matrix with Gauss-Jordan elimination and partial
/// pivoting. Returns `None` for a singular matrix.
pub fn mat_inverse_general(m: &[f32], n: usize) -> Option<Vec<f32>> {
    debug_assert_eq!(m.len(), n * n);
    let mut a = m.to_vec();
    let mut inv = vec![0.0f32; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }

    for col in 0..n {
        // Pivot.
        let mut piv = col;
        let mut best = a[col * n + col].abs();
        for r in col + 1..n {
            let v = a[r * n + col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-20 || !best.is_finite() {
            return None;
        }
        if piv != col {
            for j in 0..n {
                a.swap(col * n + j, piv * n + j);
                inv.swap(col * n + j, piv * n + j);
            }
        }

        let d = a[col * n + col];
        let d_inv = 1.0 / d;
        for j in 0..n {
            a[col * n + j] *= d_inv;
            inv[col * n + j] *= d_inv;
        }

        for r in 0..n {
            if r == col {
                continue;
            }
            let f = a[r * n + col];
            if f == 0.0 {
                continue;
            }
            for j in 0..n {
                a[r * n + j] = (-f).mul_add(a[col * n + j], a[r * n + j]);
                inv[r * n + j] = (-f).mul_add(inv[col * n + j], inv[r * n + j]);
            }
        }
    }
    Some(inv)
}

/// Invert a 3x3 matrix (row-major). Returns `None` when singular.
#[inline]
pub fn mat3_inverse(m: &[f32; 9]) -> Option<[f32; 9]> {
    let (a, b, c) = (m[0], m[1], m[2]);
    let (d, e, f) = (m[3], m[4], m[5]);
    let (g, h, i) = (m[6], m[7], m[8]);

    let a11 = e * i - f * h;
    let a12 = -(d * i - f * g);
    let a13 = d * h - e * g;
    let det = a * a11 + b * a12 + c * a13;
    if det.abs() < 1e-20 || !det.is_finite() {
        return None;
    }
    let id = 1.0 / det;
    Some([
        a11 * id,
        -(b * i - c * h) * id,
        (b * f - c * e) * id,
        a12 * id,
        (a * i - c * g) * id,
        -(a * f - c * d) * id,
        a13 * id,
        -(a * h - b * g) * id,
        (a * e - b * d) * id,
    ])
}

/// Invert the 4x4 affine transform used by the 1st-order 3D shape function.
#[inline]
pub fn affine4_inverse(m: &[f32; 16]) -> Option<[f32; 16]> {
    let lin = [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]];
    let lin_inv = mat3_inverse(&lin)?;
    let t = [m[3], m[7], m[11]];
    let mut out = [0.0f32; 16];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 4 + c] = lin_inv[r * 3 + c];
        }
        // -L^-1 * t
        let mut acc = 0.0f32;
        for k in 0..3 {
            acc = lin_inv[r * 3 + k].mul_add(t[k], acc);
        }
        out[r * 4 + 3] = -acc;
    }
    out[15] = 1.0;
    Some(out)
}

/// Invert the 3x3 affine transform used by the 1st-order 2D shape function.
#[inline]
pub fn affine3_inverse(m: &[f32; 9]) -> Option<[f32; 9]> {
    let lin = [m[0], m[1], m[3], m[4]];
    let det = lin[0] * lin[3] - lin[1] * lin[2];
    if det.abs() < 1e-20 || !det.is_finite() {
        return None;
    }
    let id = 1.0 / det;
    let inv = [lin[3] * id, -lin[1] * id, -lin[2] * id, lin[0] * id];
    let t = [m[2], m[5]];
    let mut out = [0.0f32; 9];
    out[0] = inv[0];
    out[1] = inv[1];
    out[3] = inv[2];
    out[4] = inv[3];
    out[2] = -(inv[0] * t[0] + inv[1] * t[1]);
    out[5] = -(inv[2] * t[0] + inv[3] * t[1]);
    out[8] = 1.0;
    Some(out)
}

/// Cholesky factorisation of a symmetric positive-definite row-major matrix.
///
/// Writes the lower triangle of `l` and returns `false` if the matrix is not
/// positive definite (in which case the caller should fall back to a general
/// inverse).
fn cholesky(a: &[f32], n: usize, l: &mut [f32]) -> bool {
    l.fill(0.0);
    for i in 0..n {
        for j in 0..=i {
            let mut acc = a[i * n + j];
            for k in 0..j {
                acc -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if acc <= 1e-20 || !acc.is_finite() {
                    return false;
                }
                l[i * n + j] = acc.sqrt();
            } else {
                l[i * n + j] = acc / l[j * n + j];
            }
        }
    }
    true
}

/// Invert a symmetric positive-definite matrix given its Cholesky factor.
fn inverse_from_cholesky(l: &[f32], n: usize, out: &mut [f32]) {
    // Invert the lower triangular factor in place into `linv`.
    let mut linv = vec![0.0f32; n * n];
    for i in 0..n {
        linv[i * n + i] = 1.0 / l[i * n + i];
        for j in 0..i {
            let mut acc = 0.0f32;
            for k in j..i {
                acc = l[i * n + k].mul_add(linv[k * n + j], acc);
            }
            linv[i * n + j] = -acc * linv[i * n + i];
        }
    }
    // H^-1 = L^-T * L^-1 ; exploit symmetry so only the upper triangle is built.
    for i in 0..n {
        for j in i..n {
            let mut acc = 0.0f32;
            for k in j..n {
                acc = linv[k * n + i].mul_add(linv[k * n + j], acc);
            }
            out[i * n + j] = acc;
            out[j * n + i] = acc;
        }
    }
}

/// Invert a symmetric matrix, preferring Cholesky and falling back to
/// Gauss-Jordan when the matrix is indefinite.
pub fn sym_inverse(a: &[f32], n: usize) -> Option<Vec<f32>> {
    let mut l = vec![0.0f32; n * n];
    if cholesky(a, n, &mut l) {
        let mut out = vec![0.0f32; n * n];
        inverse_from_cholesky(&l, n, &mut out);
        return Some(out);
    }
    mat_inverse_general(a, n)
}

/// Invert a symmetric 6x6 matrix (row-major, 36 elements).
#[inline]
pub fn sym6_inverse(m: &[f32; 36]) -> Option<[f32; 36]> {
    let mut l = [0.0f32; 36];
    if cholesky(m, 6, &mut l) {
        let mut out = [0.0f32; 36];
        inverse_from_cholesky(&l, 6, &mut out);
        return Some(out);
    }
    let v = mat_inverse_general(m, 6)?;
    let mut out = [0.0f32; 36];
    out.copy_from_slice(&v);
    Some(out)
}

/// Invert a symmetric 12x12 matrix (row-major, 144 elements).
#[inline]
pub fn sym12_inverse(m: &[f32; 144]) -> Option<[f32; 144]> {
    let mut l = [0.0f32; 144];
    if cholesky(m, 12, &mut l) {
        let mut out = [0.0f32; 144];
        inverse_from_cholesky(&l, 12, &mut out);
        return Some(out);
    }
    let v = mat_inverse_general(m, 12)?;
    let mut out = [0.0f32; 144];
    out.copy_from_slice(&v);
    Some(out)
}

/// Solve a symmetric positive-definite system in place via Cholesky.
pub fn sym_solve(a: &[f32], b: &[f32], n: usize) -> Option<Vec<f32>> {
    let inv = sym_inverse(a, n)?;
    let mut x = vec![0.0f32; n];
    for i in 0..n {
        let mut acc = 0.0f32;
        for j in 0..n {
            acc = inv[i * n + j].mul_add(b[j], acc);
        }
        x[i] = acc;
    }
    Some(x)
}

/// Eigen-decomposition of a symmetric 3x3 matrix, by cyclic Jacobi rotations.
///
/// Returns `(values, vectors)` with `values` in **ascending** order and
/// `vectors[i]` the unit eigenvector belonging to `values[i]`. A symmetric
/// matrix always has a real orthogonal decomposition, so this cannot fail; the
/// sweep loop stops once the off-diagonal mass is at rounding level.
///
/// # Why this exists
///
/// The strain stage needs the tangent plane of a neighbourhood of surface
/// points. Fitting `z = a x + b y + c` is the obvious way and is what this
/// codebase used to do, but it degenerates as the surface turns away from the
/// camera -- at 80 degrees of tilt the coefficients diverge, and a specimen
/// viewed edge-on has no such fit at all. The normal of a point set is the
/// eigenvector of the smallest eigenvalue of its scatter matrix, which is
/// orientation-free and works at any tilt.
///
/// The scatter matrix is also what a curvature or planarity diagnostic reads,
/// so the decomposition is useful outside the strain fit.
pub fn sym3_eigen(m: &[f32; 9]) -> ([f32; 3], [[f32; 3]; 3]) {
    let mut a = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            a[r][c] = m[r * 3 + c] as f64;
        }
    }
    // Accumulated rotation, columns are the eigenvectors.
    let mut v = [[0.0f64; 3]; 3];
    for i in 0..3 {
        v[i][i] = 1.0;
    }

    // Cyclic Jacobi. Six sweeps is far past convergence for a 3x3; the loop
    // exits early on the off-diagonal test below.
    for _ in 0..16 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        let diag = a[0][0].abs() + a[1][1].abs() + a[2][2].abs();
        if off <= 1e-15 * diag.max(1.0) {
            break;
        }
        for &(p, q) in &[(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = a[p][q];
            if apq == 0.0 {
                continue;
            }
            // tan(phi) from the standard Jacobi choice; the sign is taken from
            // theta rather than `signum`, which returns zero for a zero pivot
            // and would silently skip the rotation.
            let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
            let sgn = if theta >= 0.0 { 1.0 } else { -1.0 };
            let t = sgn / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;

            let (app, aqq) = (a[p][p], a[q][q]);
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;

            let r = 3 - p - q;
            let (arp, arq) = (a[r][p], a[r][q]);
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];

            for row in v.iter_mut() {
                let (vip, viq) = (row[p], row[q]);
                row[p] = c * vip - s * viq;
                row[q] = s * vip + c * viq;
            }
        }
    }

    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
    let values = [
        a[order[0]][order[0]] as f32,
        a[order[1]][order[1]] as f32,
        a[order[2]][order[2]] as f32,
    ];
    let mut vectors = [[0.0f32; 3]; 3];
    for (k, &src) in order.iter().enumerate() {
        vectors[k] = [v[0][src] as f32, v[1][src] as f32, v[2][src] as f32];
    }
    (values, vectors)
}

/// Least-squares fit of `y = c0 + c1*x1 + ... + ck*xk` using normal equations
/// with a Cholesky solve. `design` is row-major `m x (k+1)` and must include the
/// constant column.
///
/// Used by the strain module and by the local displacement-profile fits.
pub fn lstsq_normal_equations(
    design: &[f32],
    y: &[f32],
    m: usize,
    cols: usize,
) -> Option<Vec<f32>> {
    debug_assert_eq!(design.len(), m * cols);
    debug_assert_eq!(y.len(), m);

    // A = D^T D  (cols x cols, symmetric)
    let mut ata = vec![0.0f32; cols * cols];
    for i in 0..cols {
        for j in i..cols {
            let mut acc = 0.0f32;
            for r in 0..m {
                acc = design[r * cols + i].mul_add(design[r * cols + j], acc);
            }
            ata[i * cols + j] = acc;
            ata[j * cols + i] = acc;
        }
    }
    // b = D^T y
    let mut atb = vec![0.0f32; cols];
    for i in 0..cols {
        let mut acc = 0.0f32;
        for r in 0..m {
            acc = design[r * cols + i].mul_add(y[r], acc);
        }
        atb[i] = acc;
    }
    sym_solve(&ata, &atb, cols)
}

/// Least-squares solve of the tall system `A X = B` (`m >= n`) using
/// Householder QR with column pivoting.
///
/// This mirrors `Eigen::ColPivHouseholderQR::solve()`, which is what the original implementation
/// calls when fitting local displacement planes (strain) and affine maps
/// (feature-guided initialisation).  QR is preferred over the normal equations
/// there because the design matrices are frequently ill-conditioned: the points
/// fed to the fit can be nearly collinear.
///
/// The elimination runs in `f64` and only the result is narrowed back to `f32`,
/// which removes the catastrophic cancellation that a pure `f32` normal-equation
/// solve suffers on near-degenerate neighbourhoods.
///
/// `a` is row-major `m x n`; `b` is row-major `m x nrhs`.  The return value is
/// row-major `n x nrhs`, i.e. `x[i * nrhs + c]`.
///
/// All right-hand sides share one factorisation.  That is not just a constant
/// factor: column pivoting and the rank decision depend only on `A`, so solving
/// the columns together is exactly equivalent to solving them one at a time.
///
/// Returns `None` if the matrix is rank deficient.
pub fn lstsq_qr_multi(a: &[f32], b: &[f32], m: usize, n: usize, nrhs: usize) -> Option<Vec<f32>> {
    debug_assert_eq!(a.len(), m * n);
    debug_assert_eq!(b.len(), m * nrhs);
    if n == 0 || nrhs == 0 || m < n {
        return None;
    }

    // Working copy of A in row-major f64, plus the right-hand sides.
    let mut q = vec![0.0f64; m * n];
    for (dst, src) in q.iter_mut().zip(a.iter()) {
        *dst = *src as f64;
    }
    let mut rhs = vec![0.0f64; m * nrhs];
    for (dst, src) in rhs.iter_mut().zip(b.iter()) {
        *dst = *src as f64;
    }

    // Column permutation applied so far: column `j` of the working matrix came
    // from column `perm[j]` of the original `a`.
    let mut perm: Vec<usize> = (0..n).collect();

    // Squared norm of every column; recomputed exactly after each step.
    let mut cnorm = vec![0.0f64; n];
    let mut cnorm_max = 0.0f64;
    for j in 0..n {
        let mut s = 0.0f64;
        for i in 0..m {
            s = q[i * n + j].mul_add(q[i * n + j], s);
        }
        cnorm[j] = s;
        cnorm_max = cnorm_max.max(s);
    }
    // Rank threshold, in the same spirit as LAPACK's `dgeqp3`:
    // a pivot column whose remaining norm falls below
    // `eps * n * max_j ||a_j||` is treated as numerically zero.
    let rank_tol = cnorm_max * f64::EPSILON * n as f64;

    // Scratch for the Householder reflector vector, reused across steps.
    let mut v = vec![0.0f64; m];

    for k in 0..n {
        // --- column pivoting: bring the largest remaining column into place ---
        let mut p = k;
        for j in k + 1..n {
            if cnorm[j] > cnorm[p] {
                p = j;
            }
        }
        // Negated on purpose: a NaN pivot makes the comparison false, so the
        // negation rejects it.  `cnorm[p] <= rank_tol` would let NaN through.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(cnorm[p] > rank_tol) {
            return None; // rank deficient
        }
        if p != k {
            for i in 0..m {
                q.swap(i * n + k, i * n + p);
            }
            cnorm.swap(k, p);
            perm.swap(k, p);
        }

        // --- Householder reflector zeroing rows k+1..m of column k ---
        let mut norm = 0.0f64;
        for i in k..m {
            norm = q[i * n + k].mul_add(q[i * n + k], norm);
        }
        norm = norm.sqrt();
        if norm == 0.0 {
            return None;
        }
        let akk = q[k * n + k];
        // Pick the sign that avoids cancellation in `akk - alpha`.
        let alpha = if akk >= 0.0 { -norm } else { norm };
        // v = x - alpha*e1, restricted to rows k..m.
        v[0] = akk - alpha;
        let mut vnorm2 = v[0] * v[0];
        for i in k + 1..m {
            let vi = q[i * n + k];
            v[i - k] = vi;
            vnorm2 = vi.mul_add(vi, vnorm2);
        }
        // As above: reject NaN as well as an exactly-zero reflector norm.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(vnorm2 > 0.0) {
            return None;
        }
        let beta = 2.0 / vnorm2;

        // Apply H = I - beta*v*v^T to the trailing columns and the right-hand
        // sides.  The reflector is read from `v`, never from the matrix being
        // updated -- column k is overwritten in place by the j == k iteration.
        for j in k..n {
            let mut s = 0.0f64;
            for i in k..m {
                s = v[i - k].mul_add(q[i * n + j], s);
            }
            s *= beta;
            for i in k..m {
                q[i * n + j] -= s * v[i - k];
            }
        }
        for c in 0..nrhs {
            let mut s = 0.0f64;
            for i in k..m {
                s = v[i - k].mul_add(rhs[i * nrhs + c], s);
            }
            s *= beta;
            for i in k..m {
                rhs[i * nrhs + c] -= s * v[i - k];
            }
        }

        // Refresh the trailing column norms (exact, not a downdate estimate).
        for j in k + 1..n {
            let mut s = 0.0f64;
            for i in k + 1..m {
                s = q[i * n + j].mul_add(q[i * n + j], s);
            }
            cnorm[j] = s;
        }
    }

    // --- back substitution on the leading n x n upper triangle ---
    let mut x = vec![0.0f64; n * nrhs];
    for c in 0..nrhs {
        for i in (0..n).rev() {
            let mut s = rhs[i * nrhs + c];
            for j in i + 1..n {
                s = (-q[i * n + j]).mul_add(x[j * nrhs + c], s);
            }
            let d = q[i * n + i];
            // A non-finite pivot would silently poison every output, so reject
            // it the same way as a zero one.
            if !d.is_finite() || d.abs() < 1e-30 {
                return None;
            }
            x[i * nrhs + c] = s / d;
        }
    }

    // Undo the column permutation.
    let mut out = vec![0.0f32; n * nrhs];
    for j in 0..n {
        for c in 0..nrhs {
            out[perm[j] * nrhs + c] = x[j * nrhs + c] as f32;
        }
    }
    Some(out)
}

/// Single right-hand side convenience wrapper around [`lstsq_qr_multi`].
pub fn lstsq_qr(a: &[f32], b: &[f32], m: usize, n: usize) -> Option<Vec<f32>> {
    lstsq_qr_multi(a, b, m, n, 1)
}

/// Solve a symmetric positive-definite system in `f64`, by Cholesky.
///
/// [`sym_solve`] is `f32`, which is the right width for the small, well-scaled
/// systems the DIC fits produce.  Calibration is not that kind of system: its
/// normal equations mix focal lengths in the thousands with distortion
/// coefficients in the hundredths, so the entries of `J^T J` span ten orders of
/// magnitude.  Narrowing that to `f32` leaves roughly one significant digit on
/// the small eigenvalues -- and those are precisely the ones that decide the
/// step direction for the parameters that are hardest to pin down.  The
/// factorisation therefore runs end to end in `f64`.
///
/// Returns `None` when the matrix is not positive definite, which a
/// Levenberg-Marquardt caller reads as "increase the damping" rather than as a
/// failure.
pub fn sym_solve_f64(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    debug_assert_eq!(a.len(), n * n);
    debug_assert_eq!(b.len(), n);
    if n == 0 {
        return Some(Vec::new());
    }

    // A = L L^T, built column by column in `l`.
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut acc = a[i * n + j];
            for k in 0..j {
                acc -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !acc.is_finite() || acc <= 0.0 {
                    return None;
                }
                l[i * n + j] = acc.sqrt();
            } else {
                l[i * n + j] = acc / l[j * n + j];
            }
        }
    }

    // Forward substitution: L y = b.
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut acc = b[i];
        for k in 0..i {
            acc -= l[i * n + k] * y[k];
        }
        y[i] = acc / l[i * n + i];
    }

    // Back substitution: L^T x = y.
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut acc = y[i];
        for k in i + 1..n {
            acc -= l[k * n + i] * x[k];
        }
        x[i] = acc / l[i * n + i];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_identity(m: &[f32], n: usize) {
        for i in 0..n {
            for j in 0..n {
                let expect = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (m[i * n + j] - expect).abs() < 1e-3,
                    "({i},{j}) = {} != {expect}",
                    m[i * n + j]
                );
            }
        }
    }

    #[test]
    fn mat3_roundtrip() {
        let m = [4.0, 7.0, 2.0, 3.0, 6.0, 1.0, 2.0, 5.0, 3.0];
        let inv = mat3_inverse(&m).unwrap();
        let prod = mat_mul::<9>(&m, &inv);
        assert_identity(&prod, 3);
    }

    #[test]
    fn affine3_roundtrip() {
        let m = [1.1, 0.2, 5.0, -0.3, 0.9, -7.0, 0.0, 0.0, 1.0];
        let inv = affine3_inverse(&m).unwrap();
        let prod = mat_mul::<9>(&m, &inv);
        assert_identity(&prod, 3);
    }

    #[test]
    fn affine4_roundtrip() {
        let m = [
            1.1, 0.2, -0.05, 5.0, -0.3, 0.9, 0.1, -7.0, 0.02, 0.03, 1.05, 2.5, 0.0, 0.0, 0.0, 1.0,
        ];
        let inv = affine4_inverse(&m).unwrap();
        let prod = mat_mul::<16>(&m, &inv);
        assert_identity(&prod, 4);
    }

    #[test]
    fn symmetric_inverse_6x6() {
        // Build a well-conditioned SPD matrix.
        let mut m = [0.0f32; 36];
        for i in 0..6 {
            for j in 0..6 {
                m[i * 6 + j] = if i == j {
                    10.0
                } else {
                    0.5 / (1 + i + j) as f32
                };
            }
        }
        let inv = sym6_inverse(&m).unwrap();
        let prod = mat_mul::<36>(&m, &inv);
        assert_identity(&prod, 6);
    }

    #[test]
    fn symmetric_inverse_12x12() {
        let mut m = [0.0f32; 144];
        for i in 0..12 {
            for j in 0..12 {
                m[i * 12 + j] = if i == j {
                    4.0
                } else {
                    0.1 / (1 + i + j) as f32
                };
            }
        }
        let inv = sym12_inverse(&m).unwrap();
        let prod = mat_mul::<144>(&m, &inv);
        assert_identity(&prod, 12);
    }

    #[test]
    fn singular_is_detected() {
        let m = [1.0, 2.0, 2.0, 4.0];
        assert!(mat3_inverse(&[1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0]).is_none());
        assert!(mat_inverse_general(&m, 2).is_none());
    }

    #[test]
    fn least_squares_recovers_plane() {
        // y = 2 + 3*x0 - 1.5*x1
        let pts = [
            (0.0f32, 0.0f32),
            (1.0, 0.0),
            (0.0, 1.0),
            (2.0, 1.0),
            (-1.0, 2.0),
            (3.0, -2.0),
        ];
        let mut design = Vec::new();
        let mut y = Vec::new();
        for (a, b) in pts {
            design.extend_from_slice(&[1.0, a, b]);
            y.push(2.0 + 3.0 * a - 1.5 * b);
        }
        let c = lstsq_normal_equations(&design, &y, pts.len(), 3).unwrap();
        assert!((c[0] - 2.0).abs() < 1e-4);
        assert!((c[1] - 3.0).abs() < 1e-4);
        assert!((c[2] + 1.5).abs() < 1e-4);
    }

    #[test]
    fn qr_least_squares_recovers_plane() {
        // Same problem as above, solved with QR instead of the normal equations.
        let pts = [
            (0.0f32, 0.0f32),
            (1.0, 0.0),
            (0.0, 1.0),
            (2.0, 1.0),
            (-1.0, 2.0),
            (3.0, -2.0),
        ];
        let mut design = Vec::new();
        let mut y = Vec::new();
        for (a, b) in pts {
            design.extend_from_slice(&[1.0, a, b]);
            y.push(2.0 + 3.0 * a - 1.5 * b);
        }
        let c = lstsq_qr(&design, &y, pts.len(), 3).unwrap();
        assert!((c[0] - 2.0).abs() < 1e-5, "c0 = {}", c[0]);
        assert!((c[1] - 3.0).abs() < 1e-5, "c1 = {}", c[1]);
        assert!((c[2] + 1.5).abs() < 1e-5, "c2 = {}", c[2]);
    }

    #[test]
    fn qr_least_squares_handles_nearly_collinear_points() {
        // The realistic DIC failure mode: every neighbour POI sits almost on a
        // single line, so the design matrix is badly conditioned.  The normal
        // equations square that conditioning and lose most of the answer; QR
        // keeps it.  Fit y = 1 + 0.5x + 1000*t over nearly-collinear points.
        let pts = [
            (0.0f32, 0.0f32),
            (1.0, 0.010),
            (2.0, 0.020),
            (3.0, 0.030),
            (4.0, 0.0401),
        ];
        let mut design = Vec::new();
        let mut y = Vec::new();
        for (a, t) in pts {
            design.extend_from_slice(&[1.0, a, t]);
            y.push(1.0 + 0.5 * a + 1000.0 * t);
        }
        let c = lstsq_qr(&design, &y, pts.len(), 3).unwrap();
        assert!((c[0] - 1.0).abs() < 1e-2, "c0 = {}", c[0]);
        assert!((c[1] - 0.5).abs() < 1e-2, "c1 = {}", c[1]);
        assert!((c[2] - 1000.0).abs() < 1e-1, "c2 = {}", c[2]);
    }

    #[test]
    fn qr_least_squares_solves_square_exactly() {
        // 3x3 square system: QR must agree with a direct inverse.
        let a = [4.0f32, 7.0, 2.0, 3.0, 6.0, 1.0, 2.0, 5.0, 3.0];
        let b = [1.0f32, 2.0, 3.0];
        let x = lstsq_qr(&a, &b, 3, 3).unwrap();
        for i in 0..3 {
            let mut acc = 0.0f32;
            for j in 0..3 {
                acc += a[i * 3 + j] * x[j];
            }
            assert!((acc - b[i]).abs() < 1e-4, "row {i}: {acc} != {}", b[i]);
        }
    }

    #[test]
    fn qr_least_squares_rejects_rank_deficiency() {
        // Two identical columns.
        let a = [1.0f32, 1.0, 1.0, 1.0, 2.0, 2.0, 1.0, 3.0, 3.0];
        let b = [1.0f32, 2.0, 3.0];
        assert!(lstsq_qr(&a, &b, 3, 3).is_none());
    }

    /// Solving several right-hand sides at once must give exactly the same
    /// answer as solving them one at a time -- that is the whole premise of
    /// sharing the factorisation.
    #[test]
    fn qr_multi_rhs_matches_the_single_rhs_solves() {
        // Overdetermined 5x3 design matrix with two right-hand sides.
        let a = [
            1.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0,
        ];
        let b = [2.0f32, 1.0, 3.0, 5.0, 7.0, -1.0, 0.0, 2.0, 1.0, 3.0];
        let x = lstsq_qr_multi(&a, &b, 5, 3, 2).expect("full rank");
        assert_eq!(x.len(), 6);

        for c in 0..2 {
            let col: Vec<f32> = (0..5).map(|i| b[i * 2 + c]).collect();
            let single = lstsq_qr(&a, &col, 5, 3).expect("full rank");
            for i in 0..3 {
                assert_eq!(x[i * 2 + c], single[i], "x[{i}][{c}]");
            }
        }
    }

    /// A 4x4 design matrix with a degenerate column must be rejected for every
    /// right-hand side, not just the first.
    #[test]
    fn qr_multi_rhs_propagates_rank_deficiency() {
        // Rank-1 matrix (every column is a multiple of the first), so the
        // pivoting must reject it regardless of which column it starts on.
        let a = [
            1.0f32, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0, 4.0,
        ];
        let b = [
            1.0f32, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 4.0, 0.0, 0.0,
        ];
        assert_eq!(b.len(), 4 * 3);
        assert!(lstsq_qr_multi(&a, &b, 4, 4, 3).is_none());
    }

    /// With `m == n` and full rank the solve must be exact, which pins down the
    /// column-permutation bookkeeping for the multi-RHS path.
    #[test]
    fn qr_multi_rhs_solves_a_square_system_exactly() {
        // Permuted lower-triangular, so pivoting actually has to do work.
        let a = [0.0f32, 2.0, 1.0, 3.0, 0.0, 4.0, 1.0, 1.0, 1.0];
        let x_true = [1.0f32, -2.0, 3.0, 4.0, 0.5, -1.0];
        // b = a * x_true
        let mut b = [0.0f32; 6];
        for i in 0..3 {
            for c in 0..2 {
                let mut s = 0.0f32;
                for j in 0..3 {
                    s += a[i * 3 + j] * x_true[j * 2 + c];
                }
                b[i * 2 + c] = s;
            }
        }
        let x = lstsq_qr_multi(&a, &b, 3, 3, 2).expect("full rank");
        for i in 0..6 {
            assert!(
                (x[i] - x_true[i]).abs() < 1e-5,
                "x[{i}] = {} != {}",
                x[i],
                x_true[i]
            );
        }
    }
}
