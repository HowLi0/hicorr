//! What the dot detector says about one stereo pair, point by point.
//!
//! A dot grid carries no marks that identify absolute positions, so the object
//! frame comes from the lattice's own orientation in the image. If the board
//! sits differently in the two cameras -- or runs off the frame differently --
//! the same object coordinate can name two different physical dots, and the
//! reprojection then fails for reasons the error message cannot name.
//!
//! `cargo run -p hicorr-cli --release --example dot_pair_probe -- <left> <right>`

use hicorr_io::image::load_image_2d;
use hicorr_stereo::target::{detect, TargetSpec};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (left, right) = (args[0].clone(), args[1].clone());
    let rows: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let cols: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(9);
    let spec = TargetSpec::dot_grid(rows, cols, 3.5).expect("a spec");

    let a = detect(&load_image_2d(&left).expect("left"), &spec);
    let b = detect(&load_image_2d(&right).expect("right"), &spec);
    for (name, d) in [("left", &a), ("right", &b)] {
        match d {
            Ok(d) => {
                let first = d.image()[0];
                let last = d.image()[d.image().len() - 1];
                println!(
                    "{name}: {} points, image [0] = ({:.1}, {:.1}), [last] = ({:.1}, {:.1}), \
                     object[0] = ({:.1}, {:.1})",
                    d.image().len(),
                    first.x, first.y, last.x, last.y,
                    d.object()[0].x, d.object()[0].y
                );
            }
            Err(e) => println!("{name}: {e}"),
        }
    }
    // The correspondence the calibration actually uses: object index i in both.
    if let (Ok(a), Ok(b)) = (&a, &b) {
        println!("\n  i   object        left image        right image      dx     dy");
        for i in [0, 1, 8, 9, 40, 71.min(a.image().len() - 1)] {
            if i >= a.image().len() || i >= b.image().len() {
                continue;
            }
            let (l, r) = (a.image()[i], b.image()[i]);
            println!(
                " {:3}  ({:5.1},{:5.1})  ({:7.1},{:7.1})  ({:7.1},{:7.1})  {:6.1} {:6.1}",
                i, a.object()[i].x, a.object()[i].y, l.x, l.y, r.x, r.y, r.x - l.x, r.y - l.y
            );
        }
    }
}
