//! Is the analytic parallax field actually the disparity field?
//!
//! `parallax_plane_at` samples a plane at the working distance, projects each
//! sample into both cameras, and fits `d = a·u + b·v + c` to the result. That is
//! an **affine approximation of a hyperbolic field**, and the question this
//! answers is how much the approximation costs.
//!
//! It matters because the field is used to seed the epipolar search. On the DIC
//! Challenge rig the model's gradient across the frame was twenty times the
//! gradient the search actually measured, which is either a broken model or a
//! broken measurement -- and a wrong seed is a search that starts a hundred
//! pixels from the peak and locks onto whatever correlates there.
//!
//! The test is synthetic on purpose: a rig with exact geometry and no
//! distortion, so the only thing under test is the fit.
//!
//! `cargo run -p hicorr-cli --release --example parallax_check`

use std::sync::Arc;

use hicorr::parallax_plane_at;
use hicorr_core::point::{Point2D, Point3D};
use hicorr_stereo::calibration::{Calibration, CameraExtrinsics, CameraIntrinsics};
use hicorr_stereo::solve;

const W: usize = 2448;
const H: usize = 2048;
const F: f32 = 12000.0;
const BASELINE: f32 = 90.0;
const ANGLE_DEG: f32 = 25.0;
const DISTANCE: f32 = 190.0;

/// The rig the DIC Challenge sample was solved into, so the model's own error can
/// be compared against what the pipeline measured there.
fn challenge_rig() -> (Calibration, Calibration) {
    let k0 = CameraIntrinsics {
        fx: 12605.90,
        fy: 12561.31,
        fs: 0.0,
        cx: 874.23,
        cy: 1113.13,
        k1: -0.20693,
        k2: 10.29222,
        k3: -278.35890,
        p1: -0.00221,
        p2: -0.00892,
        ..CameraIntrinsics::new()
    };
    let k1 = CameraIntrinsics {
        fx: 12659.30,
        fy: 12619.26,
        fs: 0.0,
        cx: 845.42,
        cy: 1101.78,
        k1: 0.09502,
        k2: -19.54071,
        k3: 666.86160,
        p1: -0.00013,
        p2: -0.01111,
        ..CameraIntrinsics::new()
    };
    let first = Calibration::new(k0, CameraExtrinsics::new()).expect("cam 0");
    let second = Calibration::new(
        k1,
        CameraExtrinsics {
            rx: 0.0,
            ry: 0.0,
            rz: 0.0,
            tx: -85.586784,
            ty: 0.050964117,
            tz: 26.854828,
        },
    )
    .expect("cam 1");
    // The rotation lives in the matrix, which `CameraExtrinsics` does not take
    // from a vector here; the model only reads `rotation_matrix`, so it is set
    // directly through the calibration's own field.
    let mut second = second;
    second.rotation_matrix = [
        0.88490635,
        0.010240526,
        0.46565637,
        -0.011295301,
        0.99993604,
        -0.0005252534,
        -0.46563196,
        -0.0047949287,
        0.8849655,
    ];
    (first, second)
}

fn main() {
    let intrinsics = CameraIntrinsics {
        fx: F,
        fy: F,
        fs: 0.0,
        cx: (W as f32 - 1.0) * 0.5,
        cy: (H as f32 - 1.0) * 0.5,
        ..CameraIntrinsics::new()
    };

    // Camera 1 at the origin looking down +z; camera 2 at (-B, 0, 0), rotated to
    // converge on the point (0, 0, Z).
    let phi = -(ANGLE_DEG.to_radians() as f32);
    let (s, c) = phi.sin_cos();
    let rotation = [c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c];
    // x_cam = R (X - C), so t = -R C with C = (-B, 0, 0).
    let centre = (-BASELINE, 0.0f32, 0.0);
    let t = [
        -(rotation[0] * centre.0 + rotation[1] * centre.1 + rotation[2] * centre.2),
        -(rotation[3] * centre.0 + rotation[4] * centre.1 + rotation[5] * centre.2),
        -(rotation[6] * centre.0 + rotation[7] * centre.1 + rotation[8] * centre.2),
    ];

    let mut intrinsics = intrinsics;
    let first = Calibration::new(intrinsics, CameraExtrinsics::new()).expect("camera 1");
    let second = Calibration::new(
        intrinsics,
        CameraExtrinsics {
            rx: 0.0,
            ry: phi,
            rz: 0.0,
            tx: t[0],
            ty: t[1],
            tz: t[2],
        },
    )
    .expect("camera 2");

    // A second rig, taken from the DIC Challenge sample's own solve, so the
    // model's error there can be compared against the 100 px disagreement the
    // pipeline showed.
    let (first, second, intrinsics) = if std::env::var("CHALLENGE").is_ok() {
        let (a, b) = challenge_rig();
        let k = a.intrinsics;
        (a, b, k)
    } else {
        (first, second, intrinsics)
    };

    // What the calibration thinks the baseline is.
    let bc = second.centre();
    let ac = first.centre();
    println!(
        "rig: f {F}, baseline {:.2} mm, angle {ANGLE_DEG} deg, plane at {DISTANCE} mm",
        ((bc.x - ac.x).powi(2) + (bc.y - ac.y).powi(2) + (bc.z - ac.z).powi(2)).sqrt()
    );

    let _ = challenge_rig;
    let model = parallax_plane_at(&first, &second, DISTANCE, (W, H)).expect("a model");
    println!(
        "model: dx = {:+.5} u {:+.5} v {:+.2}   dy = {:+.5} u {:+.5} v {:+.2}",
        model.0[0], model.0[1], model.0[2], model.1[0], model.1[1], model.1[2]
    );

    // The truth: back-project each sensor point onto the plane, project it into
    // camera 2, and subtract. No fitting anywhere.
    let identity = CameraExtrinsics::new();
    let mut worst = 0.0f32;
    let mut acc = 0.0f64;
    let mut n = 0usize;
    let mut rows = Vec::new();
    for j in 0..5 {
        let mut line = String::new();
        for i in 0..5 {
            let u = W as f32 * (0.1 + 0.2 * i as f32);
            let v = H as f32 * (0.1 + 0.2 * j as f32);
            let sensor = Point2D::new(u, v);
            let image = first.sensor_to_image(sensor);
            let world = Point3D::new(
                image.x * DISTANCE,
                image.y * DISTANCE,
                DISTANCE,
            );
            let a = solve::project(&intrinsics, &identity, world);
            let b = solve::project(&intrinsics, &second.extrinsics, world);
            let (dx, dy) = (b.x - a.x, b.y - a.y);
            let (mx, my) = (
                model.0[0] * (u - W as f32 * 0.5) + model.0[1] * (v - H as f32 * 0.5) + model.0[2],
                model.1[0] * (u - W as f32 * 0.5) + model.1[1] * (v - H as f32 * 0.5) + model.1[2],
            );
            let e = ((mx - dx).powi(2) + (my - dy).powi(2)).sqrt();
            worst = worst.max(e);
            acc += (e as f64) * (e as f64);
            n += 1;
            line.push_str(&format!("{e:6.2} "));
            if i == 2 || j == 2 {
                println!(
                    "    ({u:6.0},{v:6.0}) model ({mx:8.2},{my:8.2}) true ({dx:8.2},{dy:8.2})"
                );
            }
        }
        rows.push(line);
    }
    println!("\nmodel error against the exact disparity, px:");
    for (j, line) in rows.iter().enumerate() {
        println!("  y {:.0}%  {line}", (0.1 + 0.2 * j as f32) * 100.0);
    }
    println!(
        "\n  rms {:.2} px, worst {worst:.2} px over {n} samples",
        (acc / n as f64).sqrt()
    );

    // And the gradient, which is what the DIC Challenge comparison disagreed on.
    let gx_model = model.0[0];
    let gx_true = {
        let a = truth_at(&first, &second, &intrinsics, Point2D::new(W as f32 * 0.2, H as f32 * 0.5));
        let b = truth_at(&first, &second, &intrinsics, Point2D::new(W as f32 * 0.8, H as f32 * 0.5));
        (b.0 - a.0) / (W as f32 * 0.6)
    };
    println!("  dx/du: model {gx_model:+.5}, exact {gx_true:+.5} per px");
    let _ = Arc::new(0);
}

fn truth_at(
    first: &Calibration,
    second: &Calibration,
    intrinsics: &CameraIntrinsics,
    sensor: Point2D,
) -> (f32, f32) {
    let identity = CameraExtrinsics::new();
    let image = first.sensor_to_image(sensor);
    let world = Point3D::new(image.x * DISTANCE, image.y * DISTANCE, DISTANCE);
    let a = solve::project(intrinsics, &identity, world);
    let b = solve::project(intrinsics, &second.extrinsics, world);
    (b.x - a.x, b.y - a.y)
}
