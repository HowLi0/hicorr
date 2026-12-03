//! How accurately the dot detector places a centre, on an image whose answer is
//! known.
//!
//! The real calibration data leaves a 0.9 px homography residual, and a
//! homography is exact for a flat target under any pinhole camera. So either the
//! board is not flat or the centres are wrong, and the two want opposite fixes:
//! one is a new target, the other is a new detector. This separates them by
//! handing the detector an image that cannot be non-planar.
//!
//! The image is built to match the real one where it matters: the same dot
//! diameter, the same pitch, the same 2.5x illumination ramp across the frame,
//! the same edge softness. The gradient is the variable under test -- a centroid
//! weighted by intensity is only unbiased when the background under the dot is
//! uniform, and a global threshold on a ramped background is exactly how that
//! assumption breaks.
//!
//! `cargo run -p hicorr-cli --release --example dot_synth`

use hicorr_core::image::Image2D;
use hicorr_core::point::Point2D;
use hicorr_stereo::target::{dot_centres, flatten};

const PITCH: f32 = 222.0;
const RADIUS: f32 = 25.0;
const W: usize = 2000;
const H: usize = 1800;
const SS: usize = 4;

fn main() {
    for (label, gradient, blur, noise) in [
        ("flat, no noise", 0.0f32, 1.0f32, 0.0f32),
        ("flat, blurred", 0.0, 2.0, 0.0),
        ("ramp 2.5x", 0.6, 2.0, 0.0),
        ("ramp 2.5x + noise", 0.6, 2.0, 3.0),
        ("flat + noise", 0.0, 2.0, 3.0),
    ] {
        let (image, truth) = render(gradient, blur, noise);
        let flat = flatten(&image);
        let found = dot_centres(&flat);
        let points: Vec<Point2D> = found.iter().map(|(p, _, _)| *p).collect();

        // Pair each detection with the nearest truth point; a detection further
        // than half a pitch from any of them is a spurious blob, not a centre.
        let mut errors: Vec<(f32, f32)> = Vec::new();
        let mut matched = 0usize;
        for t in &truth {
            let mut best = f32::INFINITY;
            let mut pick = None;
            for p in &points {
                let d = (p.x - t.x).powi(2) + (p.y - t.y).powi(2);
                if d < best {
                    best = d;
                    pick = Some(*p);
                }
            }
            if let Some(p) = pick {
                if best.sqrt() < PITCH * 0.4 {
                    errors.push((p.x - t.x, p.y - t.y));
                    matched += 1;
                }
            }
        }
        let n = errors.len().max(1) as f32;
        let (mx, my) = (
            errors.iter().map(|e| e.0).sum::<f32>() / n,
            errors.iter().map(|e| e.1).sum::<f32>() / n,
        );
        let rms = (errors.iter().map(|e| e.0 * e.0 + e.1 * e.1).sum::<f32>() / n).sqrt();
        let worst = errors
            .iter()
            .map(|e| (e.0 * e.0 + e.1 * e.1).sqrt())
            .fold(0.0f32, f32::max);
        println!(
            "  {label:20} found {:3}/{:3}  mean ({mx:+.4},{my:+.4})  rms {rms:.4} px  worst {worst:.4}",
            matched,
            truth.len()
        );
    }
}

/// Dark discs on a light background, with an optional horizontal illumination
/// ramp, a separable blur, and additive noise.
fn render(gradient: f32, blur: f32, noise: f32) -> (Image2D, Vec<Point2D>) {
    let cols = (W as f32 / PITCH) as usize;
    let rows = (H as f32 / PITCH) as usize;
    let origin = (PITCH * 0.5, PITCH * 0.5);
    let mut truth = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            // A disc centred at continuous coordinate `s` lands on pixel index
            // `s - 0.5`, because pixel `i` covers `[i, i+1)`. The detector works
            // in pixel indices, so the truth has to as well; without this the
            // measurement reads as a half-pixel bias that is not there.
            truth.push(Point2D::new(
                origin.0 + c as f32 * PITCH - 0.5,
                origin.1 + r as f32 * PITCH - 0.5,
            ));
        }
    }

    let mut data = vec![0.0f32; W * H];
    let step = 1.0 / SS as f32;
    for y in 0..H {
        for x in 0..W {
            let mut acc = 0.0f32;
            for sy in 0..SS {
                for sx in 0..SS {
                    let px = x as f32 + (sx as f32 + 0.5) * step;
                    let py = y as f32 + (sy as f32 + 0.5) * step;
                    let mut on = false;
                    for t in &truth {
                        let dx = px - t.x;
                        let dy = py - t.y;
                        if dx * dx + dy * dy <= RADIUS * RADIUS {
                            on = true;
                            break;
                        }
                    }
                    if !on {
                        acc += 1.0;
                    }
                }
            }
            data[y * W + x] = acc / (SS * SS) as f32;
        }
    }

    // The illumination the real frames have: about 46 at one corner and 120 at
    // the other, which is what a single global threshold cannot survive.
    if gradient > 0.0 {
        for y in 0..H {
            for x in 0..W {
                let t = (x as f32 / W as f32) * 0.7 + (y as f32 / H as f32) * 0.3;
                let gain = 1.0 + gradient * t;
                data[y * W + x] *= gain;
            }
        }
    }

    if blur > 0.0 {
        data = gaussian(data, W, H, blur);
    }

    if noise > 0.0 {
        let mut seed = 0x2545F4914F6CDD1Du64;
        for v in data.iter_mut() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let u = (seed >> 11) as f32 / (1u64 << 53) as f32;
            // Box-Muller from one uniform is enough for a noise floor.
            let u2 = ((seed >> 40) as f32 / (1u64 << 24) as f32).max(1e-6);
            let g = (-2.0 * u2.ln()).sqrt() * (2.0 * std::f32::consts::PI * u).cos();
            *v += g * noise * 0.01;
        }
    }

    let max = data.iter().cloned().fold(0.0f32, f32::max).max(1e-6);
    for v in data.iter_mut() {
        *v /= max;
    }

    (Image2D::from_vec(W, H, data).expect("dims"), truth)
}

fn gaussian(src: Vec<f32>, w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let r = (sigma * 2.5).ceil() as i64;
    let mut kernel = Vec::new();
    let mut sum = 0.0f32;
    for i in -r..=r {
        let v = (-(i * i) as f32 / (2.0 * sigma * sigma)).exp();
        kernel.push(v);
        sum += v;
    }
    for v in kernel.iter_mut() {
        *v /= sum;
    }
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (k, kv) in kernel.iter().enumerate() {
                let xx = (x as i64 + k as i64 - r).clamp(0, w as i64 - 1) as usize;
                acc += src[y * w + xx] * kv;
            }
            tmp[y * w + x] = acc;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (k, kv) in kernel.iter().enumerate() {
                let yy = (y as i64 + k as i64 - r).clamp(0, h as i64 - 1) as usize;
                acc += tmp[yy * w + x] * kv;
            }
            out[y * w + x] = acc;
        }
    }
    out
}
