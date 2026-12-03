//! Sub-pixel bias and noise floor: the measurement every accuracy claim is
//! checked against.
//!
//! # Why this exists
//!
//! "The refinement is accurate to a hundredth of a pixel" is a claim about a
//! *number*, and a number cannot be improved without being measured. This
//! example is that measurement. It answers three questions, each with its own
//! section below:
//!
//! 1. **Interpolation bias.** How far is the estimated displacement from the
//!    truth, as a function of the sub-pixel phase? A cubic B-spline is not an
//!    exact resampler, and its error is periodic in the fractional part of the
//!    displacement -- so it is a bias, not noise, and it goes straight into
//!    strain. The curve this prints is the number to watch when the interpolant
//!    changes.
//! 2. **Noise floor.** How does the standard deviation of the estimate grow
//!    with image noise? This is `sigma_u` in every error budget downstream, and
//!    it is what a larger subset or a higher-order interpolant is bought to
//!    reduce.
//! 3. **Strain resolution.** How does the strain noise scale with the
//!    neighbourhood size? `sigma_eps ~ sigma_u / (L * sqrt(N))`, and this is
//!    where that formula stops being theory.
//!
//! # Why the ground truth is exact
//!
//! The obvious way to synthesise a shifted image is to shift an existing one
//! through the same interpolator being tested. That measures the interpolator
//! against itself and reports zero bias.
//!
//! Instead, the speckle is a *continuous* field -- a sum of Gaussian blobs at
//! fixed continuous centres -- and every image is that field evaluated at the
//! warped coordinates. A shift of `u` pixels is exactly `u` pixels of the
//! continuous field, with no resampling anywhere, so the residual is the
//! correlator's and nothing else's.
//!
//! Run with:
//!
//! ```text
//! cargo run --release --example subpixel_bias
//! ```

use std::sync::Arc;

use hicorr_core::image::Image2D;
use hicorr_core::interp::{Bspline2D, Interpolation2D, QuinticBspline2D};
use hicorr_core::poi::{grid_poi_2d, Poi2D};
use hicorr_dic::config::Dic2D;
use hicorr_dic::icgn::Icgn2D1;
use hicorr_dic::strain::Strain;

/// Which target-image interpolant to measure.
///
/// The whole point of the harness is to answer "did the interpolant change
/// help", so it measures both and prints them side by side. The cubic is the
/// solver's default; the quintic is built here and handed over.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Interp {
    Cubic,
    Quintic,
}

impl Interp {
    fn name(self) -> &'static str {
        match self {
            Interp::Cubic => "cubic",
            Interp::Quintic => "quintic",
        }
    }
}

// ---------------------------------------------------------------------------
// A continuous speckle field
// ---------------------------------------------------------------------------

/// One Gaussian speckle.
struct Blob {
    cx: f32,
    cy: f32,
    /// `1 / (2 sigma^2)`, precomputed because it is used per sample.
    inv2s2: f32,
    amp: f32,
}

/// A sum of Gaussian blobs, evaluated in closed form.
///
/// Blobs are bucketed on a grid of `3 sigma` so that a sample only has to look
/// at its own cell and the eight around it. That is what keeps a 256x256 field
/// with ten thousand blobs interactive.
struct Field {
    w: usize,
    h: usize,
    cell: f32,
    nx: usize,
    ny: usize,
    buckets: Vec<Vec<Blob>>,
}

impl Field {
    fn new(w: usize, h: usize, sigma: f32, seed: u32) -> Self {
        let mut state = seed | 1;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let mut uniform = move || (next() >> 8) as f32 / 16_777_216.0;

        // One blob per `(2 sigma)^2` of area: roughly full coverage, which is
        // where a speckle pattern carries the most gradient per unit noise.
        let area = w as f32 * h as f32;
        let n = (area / (4.0 * sigma * sigma)).max(1.0) as usize;
        let cell = 3.0 * sigma;
        let nx = (w as f32 / cell).ceil() as usize + 2;
        let ny = (h as f32 / cell).ceil() as usize + 2;
        let mut buckets: Vec<Vec<Blob>> = (0..nx * ny).map(|_| Vec::new()).collect();
        let inv2s2 = 1.0 / (2.0 * sigma * sigma);
        for _ in 0..n {
            let cx = uniform() * w as f32;
            let cy = uniform() * h as f32;
            // A spread of amplitudes, so the pattern is not a lattice of equal
            // bumps: real speckle is a random superposition.
            let amp = 0.25 + 0.75 * uniform();
            let b = Blob {
                cx,
                cy,
                inv2s2,
                amp,
            };
            let ix = (cx / cell) as usize;
            let iy = (cy / cell) as usize;
            buckets[iy * nx + ix].push(b);
        }
        Field {
            w,
            h,
            cell,
            nx,
            ny,
            buckets,
        }
    }

    /// The field's value at a continuous point.
    #[inline]
    fn sample(&self, x: f32, y: f32) -> f32 {
        let ix = (x / self.cell) as i32;
        let iy = (y / self.cell) as i32;
        let mut sum = 0.0f32;
        for by in (iy - 1)..=(iy + 1) {
            if by < 0 || by as usize >= self.ny {
                continue;
            }
            for bx in (ix - 1)..=(ix + 1) {
                if bx < 0 || bx as usize >= self.nx {
                    continue;
                }
                for b in &self.buckets[by as usize * self.nx + bx as usize] {
                    let dx = x - b.cx;
                    let dy = y - b.cy;
                    sum += b.amp * (-(dx * dx + dy * dy) * b.inv2s2).exp();
                }
            }
        }
        sum
    }
}

/// A fixed affine map from field value to grey level.
///
/// One map for every image in a run: computing it per image would make the
/// reference and the target differ by a gain, which ZNCC tolerates but a bias
/// measurement should not have to.
struct Tone {
    offset: f32,
    gain: f32,
}

impl Tone {
    fn of(field: &Field) -> Self {
        // Statistics from a coarse grid -- 32 x 32 samples is plenty for a mean
        // and a standard deviation, and it costs a thousandth of a full render.
        let mut values = Vec::with_capacity(1024);
        for j in 0..32 {
            for i in 0..32 {
                let x = (i as f32 + 0.5) * field.w as f32 / 32.0;
                let y = (j as f32 + 0.5) * field.h as f32 / 32.0;
                values.push(field.sample(x, y));
            }
        }
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>()
            / (values.len() - 1) as f32;
        let sd = var.sqrt().max(1e-6);
        // 8-bit sensor, mean 128, roughly 100 grey levels of contrast: a
        // realistic machine-vision exposure.
        Tone {
            offset: 128.0 - 100.0 * mean / sd,
            gain: 100.0 / sd,
        }
    }
}

impl Field {
    /// Render an image by sampling the field at the coordinates the warp maps
    /// each pixel to.
    ///
    /// `warp(x, y)` returns the *material* coordinate that ends up at pixel
    /// `(x, y)`, i.e. the inverse of the displacement. A rigid translation of
    /// `(u, v)` is therefore `(x - u, y - v)`.
    fn render(&self, tone: &Tone, warp: impl Fn(f32, f32) -> (f32, f32)) -> Image2D {
        // `from_fn` hands the closure `(row, col)`; the warp speaks `(x, y)`.
        Image2D::from_fn(self.w, self.h, |row, col| {
            let (fx, fy) = warp(col as f32, row as f32);
            (tone.offset + tone.gain * self.sample(fx, fy)).clamp(0.0, 255.0)
        })
    }
}

// ---------------------------------------------------------------------------
// Correlation harness
// ---------------------------------------------------------------------------

const IMAGE: usize = 256;
const SUBSET_RADIUS: i32 = 20;
/// POI spacing. Smaller than the subset, so the estimates are not independent
/// -- that is deliberate: it is the same oversampling a real run uses, and the
/// *spread* across them is still a fair proxy for `sigma_u`.
const SPACING: f32 = 12.0;

fn poi_grid() -> Vec<Poi2D> {
    let margin = SUBSET_RADIUS as f32 + 8.0;
    let far = IMAGE as f32 - margin;
    grid_poi_2d(margin, far, SPACING, margin, far, SPACING)
}

/// Correlate one pair and return the estimates, in grid order.
fn correlate(
    ref_img: &Arc<Image2D>,
    tar_img: &Arc<Image2D>,
    guess_u: f32,
    interp: Interp,
    pois: &mut [Poi2D],
) {
    for p in pois.iter_mut() {
        p.deformation = Default::default();
        p.deformation.u = guess_u;
        p.result = Default::default();
    }
    let mut builder = Icgn2D1::builder()
        .images(ref_img.clone(), tar_img.clone())
        .subset(SUBSET_RADIUS, SUBSET_RADIUS)
        .iteration(1e-5, 60);
    if interp == Interp::Quintic {
        builder = builder.interpolation(Box::new(QuinticBspline2D::new(tar_img.clone()))
            as Box<dyn Interpolation2D>);
    }
    let mut icgn = builder.build().expect("IC-GN construction");
    icgn.prepare().expect("IC-GN preparation");
    icgn.compute_all(pois);
}

fn mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len().max(1) as f32
}

fn sample_std(v: &[f32], m: f32) -> f32 {
    if v.len() < 2 {
        return 0.0;
    }
    (v.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / (v.len() - 1) as f32).sqrt()
}

/// Box-Muller, on a xorshift -- deterministic, so a regression is a regression.
fn add_noise(img: &Image2D, sigma: f32, seed: u32) -> Image2D {
    if sigma <= 0.0 {
        return img.clone();
    }
    let mut state = seed | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut uniform = move || {
        // Open interval, so `ln` never sees zero.
        let u = (next() >> 8) as f32 / 16_777_216.0;
        (u.max(1e-7)).min(1.0 - 1e-7)
    };
    Image2D::from_fn(img.width(), img.height(), |row, col| {
        let u1 = uniform();
        let u2 = uniform();
        let g = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
        (img.at(row, col) + sigma * g).clamp(0.0, 255.0)
    })
}


// ---------------------------------------------------------------------------
// Phase 0: the interpolant on its own
// ---------------------------------------------------------------------------

/// How well each interpolant reproduces the continuous field from its samples.
///
/// This isolates the interpolant from the correlator. The IC-GN result is a
/// convolution of the two -- the bias in phase A is `interpolation error /
/// gradient`, not the error itself -- so a change that does not move the
/// correlator's bias has not necessarily failed, and a change that does not move
/// *this* has certainly not helped.
fn phase_interpolant(field: &Field, tone: &Tone) {
    println!("\n== 0. Interpolant error against the continuous field ==");
    let reference = Arc::new(field.render(tone, |x, y| (x, y)));
    let mut cubic = Bspline2D::new(reference.clone());
    cubic.prepare();
    let mut quintic = QuinticBspline2D::new(reference.clone());
    quintic.prepare();

    println!(
        "{:>8}  {:>14}  {:>14}  {:>10}",
        "phase", "cubic rms", "quintic rms", "ratio"
    );
    let mut worst = [0.0f64; 2];
    for k in 0..10 {
        let u = k as f32 / 10.0;
        let (mut sc, mut sq) = (0.0f64, 0.0f64);
        let mut n = 0usize;
        for y in (40..216).step_by(3) {
            for x in (40..216).step_by(3) {
                let xt = x as f32 + u;
                let truth = (tone.offset + tone.gain * field.sample(xt, y as f32)).clamp(0.0, 255.0);
                let c = cubic.sample(xt, y as f32);
                let q = quintic.sample(xt, y as f32);
                sc += ((c - truth) as f64).powi(2);
                sq += ((q - truth) as f64).powi(2);
                n += 1;
            }
        }
        let rc = (sc / n as f64).sqrt();
        let rq = (sq / n as f64).sqrt();
        worst[0] = worst[0].max(rc);
        worst[1] = worst[1].max(rq);
        println!(
            "{:>8.2}  {:>14.5e}  {:>14.5e}  {:>10.1}",
            u,
            rc,
            rq,
            rc / rq.max(f64::MIN_POSITIVE)
        );
    }
    println!(
        "   worst rms: cubic {:.4e}, quintic {:.4e}  ({:.1}x better)",
        worst[0],
        worst[1],
        worst[0] / worst[1].max(f64::MIN_POSITIVE)
    );
}

// ---------------------------------------------------------------------------
// Phase A: interpolation bias
// ---------------------------------------------------------------------------

fn phase_bias(field: &Field, tone: &Tone) {
    println!("\n== A. Interpolation bias (no noise, rigid translation) ==");
    println!(
        "   subset {}x{}, {} POIs",
        2 * SUBSET_RADIUS + 1,
        2 * SUBSET_RADIUS + 1,
        poi_grid().len()
    );
    println!(
        "{:>8}  {:>13}  {:>13}  {:>11}  {:>11}",
        "true u", "cubic bias", "quintic bias", "cubic sd", "quintic sd"
    );

    let reference = Arc::new(field.render(tone, |x, y| (x, y)));
    let mut worst = [0.0f32; 2];
    let steps = 20;
    for k in 0..=steps {
        let u_true = k as f32 / steps as f32;
        let target = Arc::new(field.render(tone, move |x, y| (x - u_true, y)));
        let mut bias = [0.0f32; 2];
        let mut sd = [0.0f32; 2];
        for (i, interp) in [Interp::Cubic, Interp::Quintic].into_iter().enumerate() {
            let mut pois = poi_grid();
            // The integer-pixel guess an FFT-CC stage would hand over, so the
            // test measures the refinement and not the search.
            correlate(&reference, &target, u_true.round(), interp, &mut pois);
            let est: Vec<f32> = pois
                .iter()
                .filter(|p| p.is_valid())
                .map(|p| p.deformation.u)
                .collect();
            let m = mean(&est);
            bias[i] = m - u_true;
            sd[i] = sample_std(&est, m);
            worst[i] = worst[i].max(bias[i].abs());
        }
        println!(
            "{:>8.3}  {:>13.3e}  {:>13.3e}  {:>11.2e}  {:>11.2e}",
            u_true, bias[0], bias[1], sd[0], sd[1]
        );
    }
    println!(
        "   peak |bias|: cubic {:.3e} px, quintic {:.3e} px  ({:.1}x)",
        worst[0],
        worst[1],
        worst[0] / worst[1].max(f32::MIN_POSITIVE)
    );
}

// ---------------------------------------------------------------------------
// Phase B: noise floor
// ---------------------------------------------------------------------------

fn phase_noise(field: &Field, tone: &Tone) {
    println!("\n== B. Noise floor (rigid translation, u = 0.37 px) ==");
    println!(
        "{:>10}  {:>12}  {:>12}  {:>8}",
        "noise sd", "sigma_u (px)", "bias (px)", "reps"
    );

    let u_true = 0.37f32;
    let reference = Arc::new(field.render(tone, |x, y| (x, y)));
    let clean = field.render(tone, move |x, y| (x - u_true, y));
    let n = poi_grid().len();
    let reps = 8;

    for &sigma in &[0.0f32, 0.5, 1.0, 2.0, 4.0, 8.0] {
        // estimates[poi][rep]
        let mut est = vec![vec![f32::NAN; reps]; n];
        for r in 0..reps {
            let target = Arc::new(add_noise(&clean, sigma, 7919 + r as u32));
            let mut pois = poi_grid();
            correlate(&reference, &target, u_true.round(), Interp::Cubic, &mut pois);
            for (i, p) in pois.iter().enumerate() {
                if p.is_valid() {
                    est[i][r] = p.deformation.u;
                }
            }
        }

        // `sigma_u` is the spread about each POI's own mean over realisations,
        // pooled. Taking the spread about the global mean instead would fold
        // the per-POI bias in and overstate the noise.
        let mut ss = 0.0f64;
        let mut dof = 0usize;
        let mut all = Vec::new();
        for row in &est {
            let vals: Vec<f32> = row.iter().copied().filter(|v| v.is_finite()).collect();
            if vals.len() < 2 {
                continue;
            }
            let m = mean(&vals);
            for v in &vals {
                ss += ((v - m) as f64) * ((v - m) as f64);
            }
            dof += vals.len() - 1;
            all.extend_from_slice(&vals);
        }
        let sigma_u = if dof > 0 {
            (ss / dof as f64).sqrt() as f32
        } else {
            f32::NAN
        };
        let bias = mean(&all) - u_true;
        println!(
            "{:>10.1}  {:>12.6}  {:>12.6}  {:>8}",
            sigma, sigma_u, bias, reps
        );
    }
}

// ---------------------------------------------------------------------------
// Phase C: strain resolution
// ---------------------------------------------------------------------------

fn phase_strain(field: &Field, tone: &Tone) {
    println!("\n== C. Strain noise vs neighbourhood size ==");
    println!("   uniform uniaxial strain, 2000 microstrain; true exx = 2.000e-3");
    println!(
        "{:>10}  {:>12}  {:>12}  {:>10}",
        "radius px", "mean exx", "sd exx", "sd (ustrain)"
    );

    let eps = 2.0e-3f32;
    let nu = 0.3f32;
    let cx = IMAGE as f32 / 2.0;
    let cy = IMAGE as f32 / 2.0;

    let reference = Arc::new(field.render(tone, |x, y| (x, y)));
    // The inverse of `u = eps (x - cx)`, `v = -nu eps (y - cy)`, exact to first
    // order, which is the order the strain is defined at.
    let target = Arc::new(field.render(tone, move |x, y| {
        (
            x - eps * (x - cx),
            y + nu * eps * (y - cy),
        )
    }));

    // A dense grid: the strain fit needs neighbours, and its noise falls as
    // `1 / (L sqrt(N))`, so the spacing has to be well below the smallest
    // neighbourhood or the comparison is not fair.
    let margin = 40.0f32;
    let far = IMAGE as f32 - margin;
    let mut base = grid_poi_2d(margin, far, 6.0, margin, far, 6.0);
    // Initial guess: the true displacement at each point.
    for p in base.iter_mut() {
        p.deformation.u = eps * (p.x() - cx);
        p.deformation.v = -nu * eps * (p.y() - cy);
    }

    let mut pois = base.clone();
    {
        let mut icgn = Icgn2D1::new(
            reference.clone(),
            target.clone(),
            SUBSET_RADIUS,
            SUBSET_RADIUS,
            1e-5,
            60,
        )
        .expect("IC-GN construction");
        icgn.prepare().expect("IC-GN preparation");
        icgn.compute_all(&mut pois);
    }

    for &radius in &[12.0f32, 20.0, 30.0, 45.0, 65.0] {
        let mut field_pois = pois.clone();
        let mut strain = Strain::new(radius, 7);
        strain.prepare_2d(&field_pois);
        strain.compute_2d(&mut field_pois);

        let exx: Vec<f32> = field_pois
            .iter()
            .filter(|p| p.is_valid() && p.strain_quality.is_fitted())
            .map(|p| p.strain.exx)
            .collect();
        if exx.is_empty() {
            println!("{:>10.0}  {:>12}  {:>12}  {:>10}", radius, "-", "-", "-");
            continue;
        }
        let m = mean(&exx);
        let sd = sample_std(&exx, m);
        println!(
            "{:>10.0}  {:>12.6}  {:>12.6}  {:>10.1}",
            radius,
            m,
            sd,
            sd * 1e6
        );
    }

    // The inflation factor is what says whether a neighbourhood was wide
    // enough. A perfectly regular grid gives a small number; a truncated one
    // near the ROI edge gives a large one, and that is the diagnostic a caller
    // uses to drop a point.
    let fitted: Vec<f32> = pois
        .iter()
        .filter(|p| p.strain_quality.is_fitted())
        .map(|p| p.strain_quality.inflation)
        .collect();
    if !fitted.is_empty() {
        let mut sorted = fitted.clone();
        sorted.sort_by(f32::total_cmp);
        println!(
            "   inflation: median {:.2}, p95 {:.2}, max {:.2}",
            sorted[sorted.len() / 2],
            sorted[(sorted.len() * 95) / 100],
            sorted[sorted.len() - 1]
        );
    }
}

fn main() {
    println!("hicorr sub-pixel characterisation");
    println!("  image {IMAGE}x{IMAGE}, field sigma 1.2 px, 8-bit");

    let field = Field::new(IMAGE, IMAGE, 1.2, 0x5EED_1234);
    let tone = Tone::of(&field);

    phase_interpolant(&field, &tone);
    phase_bias(&field, &tone);
    phase_noise(&field, &tone);
    phase_strain(&field, &tone);

    println!("\ndone");
}
