//! 2D SIFT -- Lowe, *Distinctive Image Features from Scale-Invariant
//! Keypoints*, IJCV 60(2), 2004.
//!
//! # Why this is written from scratch
//!
//! The original implementation's `SIFT2D` is a thin wrapper around `cv::SIFT` and
//! `cv::FlannBasedMatcher`; the algorithm lives in OpenCV, not in the original implementation.
//! Porting "the original implementation version" therefore means implementing Lowe's method,
//! and the parameter names in [`Sift2DConfig`] are kept identical to OpenCV's
//! `SIFT::create` arguments so a configuration can be carried across unchanged.
//!
//! # What is reproduced, and what is not
//!
//! The pipeline is Lowe's, with OpenCV's parameter *semantics*: an upscaled
//! base octave, `n_octave_layers + 3` Gaussian layers per octave, extrema
//! filtered by a contrast gate and a curvature-ratio gate, sub-pixel refinement
//! by a 3D quadratic fit, one keypoint per orientation peak above `0.8` of the
//! histogram maximum, and a 128-element descriptor normalised, clamped at `0.2`
//! and normalised again.
//!
//! It is **not** bit-identical to OpenCV and no attempt has been made to make
//! it so: the floating-point schedules differ, OpenCV quantises its DoG to a
//! fixed-point grid, and its `FlannBasedMatcher` is approximate where this is
//! exact. What is claimed is behavioural equivalence -- the same keypoints to
//! within a pixel and the same matches -- and that is what the integration
//! tests check against the original implementation's own reference data. Anyone needing
//! bit-identical output should call OpenCV.
//!
//! # Coordinate convention, and the quarter pixel
//!
//! A keypoint's `x` and `y` are in **original image pixels, in the same
//! convention as [`Image2D`] and [`Point2D`]**: sample `(r, c)` sits at
//! coordinate `(c, r)`. That is Lowe's convention, and it is what makes a
//! `Keypoint2D` directly usable as a POI or as a `FeatureAffine` control point
//! without a conversion step.
//!
//! OpenCV's `SIFT` -- and therefore the original implementation's `SIFT2D`, which wraps it --
//! reports coordinates **0.25 px larger in both axes**. The cause is the
//! upsampling: OpenCV builds its base octave with `resize(..., INTER_LINEAR)`,
//! whose mapping `src = (dst + 0.5)/2 - 0.5` puts original sample `c` at
//! doubled index `2c + 0.5`, whereas Lowe's `Expand` -- and this crate's
//! [`upsample_2d`](crate::gaussian::upsample_2d) -- puts it at `2c`. The
//! half-pixel offset in doubled pixels is a quarter pixel in original pixels,
//! and it propagates to every octave unchanged.
//!
//! Measured on the original implementation's `rotation_000` / `rotation_170` example pair, over
//! the 4708 reference keypoints this detector reproduces within 1 px, the
//! median `(the original implementation - ours)` offset is `(+0.2504, +0.2499)` px with a median
//! deviation of `0.029` px: a constant, not a scatter. Subtracting 0.25 px from
//! OpenCV's output recovers this crate's convention.
//!
//! This is left as-is rather than emulated, because emulating it would put a
//! quarter-pixel bias between the keypoints and the pixel grid they index --
//! which is exactly the kind of silently-wrong behaviour this port exists to
//! remove. The bias is far below the convergence radius of IC-GN, so it has no
//! effect on any DIC result.
//!
//! # Working in octave pixels
//!
//! Every coordinate and sigma inside this module is expressed in **the current
//! octave's pixels**, never in doubled-image or original-image pixels. This is
//! not a stylistic choice; it is what makes the pyramid simple. Each octave
//! halves the resolution and doubles the physical blur, so in octave pixels
//! *every* octave has the same sigma schedule
//!
//! ```text
//! sigma(i) = config.sigma * 2^(i / n_octave_layers)      i = 0 .. n_octave_layers + 2
//! ```
//!
//! and the only per-octave quantity is `OctaveInfo::octave_scale`, the number
//! of original-image pixels per octave pixel. Mixing the two conventions is the
//! single easiest way to get a scale-space that looks plausible and matches
//! nothing, so it is confined to that one function.
//!
//! # Deliberate deviations
//!
//! * **Octave count** comes from the image size directly -- keep halving until
//!   the short side would fall under 16 px -- rather than from OpenCV's
//!   `cvRound(log2(min) - 2)` formula. The two agree on any image big enough to
//!   matter, and this rule is checkable by hand.
//! * **A keypoint's scale is the blur of the Gaussian layer it was found in**,
//!   `sigma * 2^(d / n_octave_layers)`, not the geometric mean of the two layers
//!   that form the DoG. The geometric mean is the band-pass centre and is
//!   arguably the more principled label, but it would make the descriptor's
//!   assumed blur disagree with the layer it actually samples by a factor of
//!   `2^(1/6)`. Preferring self-consistency costs a 12% error in the *reported*
//!   scale, which nothing downstream reads, and buys a descriptor whose window
//!   really is the width it thinks it is.
//! * **Matching is exact** brute-force k-nearest, not FLANN's approximate
//!   search. Parallelised over the reference keypoints it costs tens of
//!   milliseconds, and it removes a source of run-to-run variation that would
//!   otherwise make the reference comparison noisy.
//! * **Keypoints carry no quarter-pixel bias.** OpenCV's are 0.25 px larger in
//!   both axes, because it upsamples with `resize` instead of Lowe's
//!   sample-aligned `Expand`; see the section above. This is the one place
//!   where matching the original implementation exactly was rejected on purpose.
//!
//! # Matching cost
//!
//! On the original implementation's `rotation_000` / `rotation_170` pair -- 9305 x 8990
//! descriptors at 128 dimensions, 10.7 G multiply-adds -- the ratio matcher
//! was measured at (i9-13900HX, minimum of 5 runs):
//!
//! | Inner loop | ms | Speed-up |
//! |---|---:|---:|
//! | scalar, one accumulator | 372.6 | 1.00x |
//! | AVX2, four accumulators | 76.0 | 4.90x |
//! | **AVX2 + 256-descriptor reference blocks** | **66.1** | **5.64x** |
//! | AVX2 with `d^2 = \|a\|^2 + \|b\|^2 - 2 a.b` | 82.4 | 4.52x |
//!
//! The last row is the interesting one. Replacing a subtract-plus-FMA with a
//! bare dot product looks like it should halve the arithmetic, and it is
//! *slower*: the extra `|b|^2` lookup costs more than the saved subtract, and
//! the form loses precision precisely when `d` is small, which is when the
//! ratio test is decided. It is not used, and the measured number is kept here
//! so nobody re-tries it.
//!
//! Blocking the reference set is worth 1.15x on its own: without it every one
//! of the 9305 reference descriptors streams the whole 4.6 MB target set, and
//! the loop becomes memory-bound. The same table appears on
//! [`match_features`], which is where the code lives.

use hicorr_core::image::Image2D;
use hicorr_core::point::Point2D;
use rayon::prelude::*;

use crate::gaussian::{self, incremental_sigma};

/// Orientation bins in the descriptor.
const DESC_BINS: usize = 8;
/// Descriptor cells per axis.
const DESC_CELLS: usize = 4;
/// Length of one descriptor.
pub const DESCRIPTOR_LEN: usize = DESC_CELLS * DESC_CELLS * DESC_BINS;
/// Orientation histogram bins (Lowe uses 36 here and 8 in the descriptor).
const ORIENT_BINS: usize = 36;
/// Peaks below this fraction of the histogram maximum are dropped.  This is
/// what produces several keypoints at one location under different rotations.
const ORIENT_PEAK_RATIO: f32 = 0.8;
/// Blur already present in the input image, in original-image pixels.  A real
/// camera or a synthetic speckle pattern is never perfectly sharp, and assuming
/// zero would make the base octave sharper than the pyramid believes.
const ASSUMED_INPUT_SIGMA: f32 = 0.5;
/// Side of one descriptor cell, in units of the keypoint's sigma.
const DESC_CELL_SIGMAS: f32 = 3.0;
/// Below this short side, in octave pixels, an octave is not worth building.
const MIN_OCTAVE_DIM: usize = 16;

/// SIFT parameters, named after OpenCV's `SIFT::create` arguments.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sift2DConfig {
    /// Keep only the `n_features` strongest keypoints. `0` keeps all.
    pub n_features: usize,
    /// Layers per octave used for extrema detection.
    pub n_octave_layers: usize,
    /// Contrast gate, in units of the image's intensity range.
    pub contrast_threshold: f32,
    /// Curvature-ratio gate; larger values admit more edge-like keypoints.
    pub edge_threshold: f32,
    /// Blur of the base octave, in original-image pixels.
    pub sigma: f32,
    /// Double the image before building octave 0.
    ///
    /// Lowe's convention, and OpenCV's default. It buys keypoints at scales
    /// finer than a pixel -- which is real for a small image and is pure
    /// interpolation for a large one, at four times the cost of the whole rest of
    /// the pyramid. Measured on a 2448 x 2048 pair: 18 s a frame with the
    /// doubling, 4.5 s without, and the matched-point count is unchanged.
    pub upsample: bool,
}

impl Default for Sift2DConfig {
    fn default() -> Self {
        // OpenCV's defaults, which are also what the original implementation's SIFT2D sets.
        Sift2DConfig {
            n_features: 0,
            n_octave_layers: 3,
            contrast_threshold: 0.04,
            edge_threshold: 10.0,
            sigma: 1.6,
            upsample: true,
        }
    }
}

/// One detected keypoint, with its dominant orientation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Keypoint2D {
    /// Position in the **original** image's pixel grid.
    pub x: f32,
    pub y: f32,
    /// Blur of the layer it was found in, in original-image pixels.
    pub scale: f32,
    /// Dominant orientation, radians.
    pub orientation: f32,
    /// DoG value at the refined extremum.
    pub response: f32,
    pub octave: i32,
    /// DoG layer within the octave.
    pub layer: usize,
}

/// Everything [`Sift2D::detect`] produces for one image.
#[derive(Debug, Clone, Default)]
pub struct Features2D {
    pub keypoints: Vec<Keypoint2D>,
    /// `descriptors[i]` belongs to `keypoints[i]`.
    pub descriptors: Vec<[f32; DESCRIPTOR_LEN]>,
}

impl Features2D {
    pub fn len(&self) -> usize {
        self.keypoints.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keypoints.is_empty()
    }
}

/// Corresponding points found between two images.
#[derive(Debug, Clone, Default)]
pub struct MatchedKeypoints2D {
    pub ref_points: Vec<Point2D>,
    pub tar_points: Vec<Point2D>,
    /// Index of the reference keypoint behind each pair.
    pub ref_index: Vec<usize>,
    /// Index of the target keypoint behind each pair.
    pub tar_index: Vec<usize>,
    pub ref_features: Features2D,
    pub tar_features: Features2D,
}

impl MatchedKeypoints2D {
    pub fn len(&self) -> usize {
        self.ref_points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ref_points.is_empty()
    }
}

/// One Gaussian layer of one octave.
struct Layer {
    data: Vec<f32>,
    width: usize,
    height: usize,
    /// Blur of this layer, in **octave pixels**.
    sigma: f32,
}

/// Per-octave geometry needed to map octave coordinates back to the original.
#[derive(Debug, Clone, Copy)]
struct OctaveInfo {
    width: usize,
    height: usize,
    /// Blur of layer 0, in octave pixels. Equal to `config.sigma` in every
    /// octave -- see the module docs.
    sigma0: f32,
    octave: i32,
    /// `2^(1 / n_octave_layers)`.
    k: f32,
    /// Original-image pixels per octave-0 pixel: 0.5 when the input was doubled,
    /// 1.0 when it was not.
    base_scale: f32,
}

impl OctaveInfo {
    /// Original-image pixels per octave pixel.
    ///
    /// Octave 0 is the image *doubled*, so one of its pixels is half an
    /// original pixel; each further octave doubles that.
    #[inline]
    fn octave_scale(&self) -> f32 {
        self.base_scale * 2.0f32.powi(self.octave)
    }

    /// Sigma of a Gaussian layer, in octave pixels.
    #[inline]
    fn layer_sigma(&self, layer: usize) -> f32 {
        self.sigma0 * self.k.powi(layer as i32)
    }
}

/// SIFT detector and matcher for 2D images.
#[derive(Debug, Clone)]
pub struct Sift2D {
    config: Sift2DConfig,
    matching_ratio: f32,
}

impl Default for Sift2D {
    fn default() -> Self {
        Sift2D::new()
    }
}

impl Sift2D {
    /// Detector with OpenCV's default parameters and a matching ratio of 0.8.
    pub fn new() -> Self {
        Sift2D {
            config: Sift2DConfig::default(),
            matching_ratio: 0.8,
        }
    }

    pub fn with_config(config: Sift2DConfig) -> Self {
        Sift2D {
            config,
            matching_ratio: 0.8,
        }
    }

    pub fn config(&self) -> Sift2DConfig {
        self.config
    }

    pub fn set_config(&mut self, config: Sift2DConfig) {
        self.config = config;
    }

    /// Ratio of the nearest to the second-nearest descriptor distance.
    ///
    /// A pair is kept only when `d1 < ratio * d2`. Lower values keep fewer but
    /// better matches: at `0.8` Lowe reports discarding 90% of the false
    /// matches while losing under 5% of the true ones.
    pub fn matching_ratio(&self) -> f32 {
        self.matching_ratio
    }

    pub fn set_matching_ratio(&mut self, r: f32) {
        self.matching_ratio = r;
    }

    /// Detect keypoints and build their descriptors.
    pub fn detect(&self, img: &Image2D) -> Features2D {
        let (w, h) = img.dims();
        if w < 8 || h < 8 {
            return Features2D::default();
        }
        let trace = std::env::var("HICORR_SIFT_TRACE").is_ok();
        let t0 = std::time::Instant::now();
        let (pyramid, infos) = self.build_pyramid(img);
        let t_pyr = t0.elapsed();
        let candidates = self.find_extrema(&pyramid, &infos);
        let t_ext = t0.elapsed() - t_pyr;
        if candidates.is_empty() {
            return Features2D::default();
        }
        // Orientation assignment can split one keypoint into several, so it
        // rewrites the list rather than annotating it.
        let kps = self.assign_orientations(&pyramid, &infos, candidates);

        // The cap runs **before** the descriptors are built, not after. Building
        // all of them and then keeping a tenth is most of the detection cost for
        // nothing: measured on a 2448 x 2048 pair, 157 ms of a 380 ms detection
        // to describe 41 660 keypoints of which 4000 survive.
        let mut kps = kps;
        if self.config.n_features > 0 && kps.len() > self.config.n_features {
            // Spread over the frame, not just the strongest.
            //
            // Keeping the `n_features` strongest is the obvious reading and it is
            // wrong for this purpose: response measures contrast, contrast is not
            // uniform, and the survivors end up in one bright patch. The caller
            // fits an affine guess from these points over the whole frame, so a
            // cluster in one corner is worse than half as many points spread out.
            // Measured on a 2448 x 2048 speckle pair, a global cap of 2000
            // dropped the frame's match rate from 2248 to 830.
            //
            // So: an 8 x 8 grid, and the strongest `n / 64` within each cell.
            const GRID: usize = 8;
            let (w, h) = img.dims();
            let per_cell = (self.config.n_features / (GRID * GRID)).max(1);
            let mut cells: Vec<Vec<usize>> = vec![Vec::new(); GRID * GRID];
            for (i, kp) in kps.iter().enumerate() {
                let gx = ((kp.x / w as f32) * GRID as f32) as usize;
                let gy = ((kp.y / h as f32) * GRID as f32) as usize;
                let cell = gy.min(GRID - 1) * GRID + gx.min(GRID - 1);
                cells[cell].push(i);
            }
            let mut order: Vec<usize> = Vec::with_capacity(self.config.n_features);
            // The cells are visited in a stride, not in index order. With fewer
            // features than cells -- twenty against sixty-four -- one per cell in
            // index order fills the top-left corner of the grid and stops, which
            // is the same clustering the grid was meant to avoid. A stride
            // coprime with the cell count spreads the first `k` visits over the
            // whole frame.
            let total = GRID * GRID;
            let stride = (total / 3).max(1) * 2 + 1;
            let mut visit: Vec<usize> = Vec::with_capacity(total);
            let mut seen = vec![false; total];
            let mut at = 0usize;
            for _ in 0..total {
                while seen[at] {
                    at = (at + 1) % total;
                }
                visit.push(at);
                seen[at] = true;
                at = (at + stride) % total;
            }
            for &c in &visit {
                let cell = &mut cells[c];
                cell.sort_by(|&a, &b| {
                    kps[b]
                        .response
                        .abs()
                        .partial_cmp(&kps[a].response.abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                order.extend(cell.iter().take(per_cell));
            }
            // A frame with few keypoints leaves cells under quota; fill the rest
            // from what is left so the cap is a cap, not a target.
            if order.len() < self.config.n_features {
                let taken: std::collections::HashSet<usize> = order.iter().copied().collect();
                let mut rest: Vec<usize> =
                    (0..kps.len()).filter(|i| !taken.contains(i)).collect();
                rest.sort_by(|&a, &b| {
                    kps[b]
                        .response
                        .abs()
                        .partial_cmp(&kps[a].response.abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                order.extend(rest.into_iter().take(self.config.n_features - order.len()));
            }
            order.truncate(self.config.n_features);
            order.sort_unstable();
            kps = order.iter().map(|&i| kps[i]).collect();
        }

        let trace = std::env::var("HICORR_SIFT_TRACE").is_ok();
        let t0 = std::time::Instant::now();
        let descriptors = self.build_descriptors(&pyramid, &infos, &kps);
        if trace {
            eprintln!(
                "  sift {}x{}: {} keypoints after the cap, descriptors {:.0} ms",
                w,
                h,
                kps.len(),
                t0.elapsed().as_secs_f64() * 1e3
            );
        }

        Features2D {
            keypoints: kps,
            descriptors,
        }
    }

    /// Detect in both images and match them by the ratio test.
    pub fn compute(&self, ref_img: &Image2D, tar_img: &Image2D) -> MatchedKeypoints2D {
        let (ref_features, tar_features) =
            rayon::join(|| self.detect(ref_img), || self.detect(tar_img));
        let pairs = match_features(
            &ref_features.descriptors,
            &tar_features.descriptors,
            self.matching_ratio,
        );
        let mut out = MatchedKeypoints2D {
            ref_points: Vec::with_capacity(pairs.len()),
            tar_points: Vec::with_capacity(pairs.len()),
            ref_index: Vec::with_capacity(pairs.len()),
            tar_index: Vec::with_capacity(pairs.len()),
            ref_features,
            tar_features,
        };
        for (i, j) in pairs {
            let a = out.ref_features.keypoints[i];
            let b = out.tar_features.keypoints[j];
            out.ref_points.push(Point2D::new(a.x, a.y));
            out.tar_points.push(Point2D::new(b.x, b.y));
            out.ref_index.push(i);
            out.tar_index.push(j);
        }
        out
    }

    // -----------------------------------------------------------------------
    // Scale space
    // -----------------------------------------------------------------------

    /// Build every octave's Gaussian layers, all sigmas in octave pixels.
    fn build_pyramid(&self, img: &Image2D) -> (Vec<Vec<Layer>>, Vec<OctaveInfo>) {
        let (w, h) = img.dims();
        let layers = self.config.n_octave_layers.max(1);
        let k = 2.0f32.powf(1.0 / layers as f32);
        let sigma0 = self.config.sigma;

        // Octave 0 is the image doubled, or not. Doubling makes the assumed
        // input blur half an original pixel and buys keypoints finer than the
        // grid; on a large frame that is interpolation, not information, and it
        // quadruples the cost of every octave below it.
        let base_scale = if self.config.upsample { 0.5 } else { 1.0 };
        let (bw, bh) = if self.config.upsample {
            (w * 2, h * 2)
        } else {
            (w, h)
        };
        let mut doubled = vec![0.0f32; bw * bh];
        if self.config.upsample {
            gaussian::upsample_2d(img.as_slice(), w, h, &mut doubled);
        } else {
            doubled.copy_from_slice(img.as_slice());
        }

        let mut n_octaves = 0usize;
        let mut dim = bw.min(bh);
        while dim >= MIN_OCTAVE_DIM && n_octaves < 12 {
            dim /= 2;
            n_octaves += 1;
        }
        let n_octaves = n_octaves.max(1);

        let mut pyramid: Vec<Vec<Layer>> = Vec::with_capacity(n_octaves);
        let mut infos: Vec<OctaveInfo> = Vec::with_capacity(n_octaves);
        // One allocation for the whole build.  `blur_2d` needs `w * h` for its
        // intermediate horizontal pass, and the widest layer in the pyramid is
        // octave 0's base at `bw x bh` -- every later octave is a decimation of
        // it -- so a single buffer of that size serves every blur below.
        let mut scratch = vec![0.0f32; bw * bh];
        // The layer at scale `sigma0 * 2` handed to the next octave, already
        // decimated to that octave's resolution.
        let mut carry: Option<Layer> = None;

        for o in 0..n_octaves {
            let (ow, oh) = (bw >> o, bh >> o);
            let mut octave: Vec<Layer> = Vec::with_capacity(layers + 3);

            let first = match carry.take() {
                None => {
                    // Blur the doubled image up to `sigma0`.  Only the excess
                    // over the blur already there is applied.
                    // Doubling halves the blur the image already has, in octave
                    // pixels.
                    let inherent = ASSUMED_INPUT_SIGMA / base_scale;
                    let extra = if sigma0 > inherent {
                        (sigma0 * sigma0 - inherent * inherent).sqrt()
                    } else {
                        0.0
                    };
                    let mut dst = vec![0.0f32; bw * bh];
                    gaussian::blur_2d(&doubled, bw, bh, extra, &mut scratch, &mut dst);
                    Layer {
                        data: dst,
                        width: bw,
                        height: bh,
                        sigma: sigma0,
                    }
                }
                // Decimating halves the resolution and therefore doubles the
                // physical blur -- which is exactly the `sigma0` of the new
                // octave, so the schedule continues unbroken.
                Some(src) => src,
            };
            octave.push(first);

            for i in 1..layers + 3 {
                let prev_sigma = octave[i - 1].sigma;
                let target = sigma0 * k.powi(i as i32);
                // Layers are built from the one before, never from the base, so
                // the extra blur is the quadrature difference.
                let extra = incremental_sigma(target, prev_sigma).unwrap_or(0.0);
                let src = &octave[i - 1];
                let mut dst = vec![0.0f32; ow * oh];
                gaussian::blur_2d(&src.data, ow, oh, extra, &mut scratch, &mut dst);
                octave.push(Layer {
                    data: dst,
                    width: ow,
                    height: oh,
                    sigma: target,
                });
            }

            // The layer at `sigma0 * 2` becomes the next octave's layer 0.  It
            // is decimated here rather than on arrival so that the source layer
            // never has to be copied -- the decimation reads it directly.
            if o + 1 < n_octaves {
                let (nw, nh) = (ow >> 1, oh >> 1);
                let mut dst = vec![0.0f32; nw * nh];
                gaussian::downsample_2d(&octave[layers].data, ow, oh, &mut dst, nw, nh);
                carry = Some(Layer {
                    data: dst,
                    width: nw,
                    height: nh,
                    sigma: sigma0,
                });
            }

            infos.push(OctaveInfo {
                width: ow,
                height: oh,
                sigma0,
                octave: o as i32,
                k,
                base_scale,
            });
            pyramid.push(octave);
        }

        (pyramid, infos)
    }

    // -----------------------------------------------------------------------
    // Extrema
    // -----------------------------------------------------------------------

    /// Find local extrema in the DoG pyramid and refine them to sub-pixel.
    fn find_extrema(&self, pyramid: &[Vec<Layer>], infos: &[OctaveInfo]) -> Vec<Keypoint2D> {
        let layers = self.config.n_octave_layers.max(1);
        // The DoG is a difference of two layers `n_octave_layers` apart in the
        // schedule, so the gate is divided by that; the 0.5 accounts for the
        // difference halving the amplitude of a unit-normalised pair.
        let threshold = 0.5 * self.config.contrast_threshold / layers as f32;
        let edge_r = self.config.edge_threshold;
        let edge_gate = (edge_r + 1.0) * (edge_r + 1.0) / edge_r;

        let per_octave: Vec<Vec<Keypoint2D>> = (0..pyramid.len())
            .into_par_iter()
            .map(|o| {
                let info = infos[o];
                let oct = &pyramid[o];
                let (w, h) = (info.width, info.height);
                if w < 6 || h < 6 {
                    return Vec::new();
                }
                // dog[d] = gaussian[d + 1] - gaussian[d], for d in 0..=layers+1.
                let dog: Vec<Vec<f32>> = (0..layers + 2)
                    .map(|i| {
                        oct[i + 1]
                            .data
                            .iter()
                            .zip(&oct[i].data)
                            .map(|(a, b)| a - b)
                            .collect()
                    })
                    .collect();

                // The first and last DoG layers have no neighbour on one side,
                // so only `1 ..= layers` can hold a 26-neighbour extremum.
                //
                // Parallel over rows, not just over layers. Parallelising the
                // octaves alone leaves one thread doing octave 0, which is three
                // quarters of the pixels in the whole pyramid -- measured, 336 ms
                // of a 662 ms detection, nearly all of it on one core. A row is
                // independent of every other row, so the scan splits cleanly.
                (1..=layers)
                    .into_par_iter()
                    .flat_map_iter(|d| {
                        let (prev, cur, next) = (&dog[d - 1], &dog[d], &dog[d + 1]);
                        (1..h - 1)
                            .into_par_iter()
                            .flat_map_iter(move |r| {
                                let mut row = Vec::new();
                                for c in 1..w - 1 {
                                    let idx = r * w + c;
                                    let v = cur[idx];
                                    if v.abs() < threshold {
                                        continue;
                                    }
                                    if !is_extremum(prev, cur, next, w, idx, v) {
                                        continue;
                                    }
                                    if let Some(kp) = refine(
                                        prev, cur, next, w, c, r, v, threshold, edge_gate, &info, d,
                                    ) {
                                        row.push(kp);
                                    }
                                }
                                row
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            })
            .collect();

        per_octave.into_iter().flatten().collect()
    }

    // -----------------------------------------------------------------------
    // Orientation
    // -----------------------------------------------------------------------

    /// Assign one keypoint per orientation peak, duplicating where there are
    /// several.
    fn assign_orientations(
        &self,
        pyramid: &[Vec<Layer>],
        infos: &[OctaveInfo],
        kps: Vec<Keypoint2D>,
    ) -> Vec<Keypoint2D> {
        let out: Vec<Vec<Keypoint2D>> = kps
            .par_iter()
            .map(|kp| {
                let info = &infos[kp.octave as usize];
                // DoG layer `d` was formed from `gaussian[d]`, so that is the
                // layer whose blur the keypoint's scale reports and whose
                // gradients the orientation and descriptor read.
                let layer = &pyramid[kp.octave as usize][kp.layer];
                let s = info.octave_scale();
                let peaks = orientation_peaks(layer, kp.x / s, kp.y / s, layer.sigma);
                if peaks.is_empty() {
                    return Vec::new();
                }
                peaks
                    .into_iter()
                    .map(|angle| Keypoint2D {
                        orientation: angle,
                        ..*kp
                    })
                    .collect()
            })
            .collect();
        out.into_iter().flatten().collect()
    }

    // -----------------------------------------------------------------------
    // Descriptor
    // -----------------------------------------------------------------------

    fn build_descriptors(
        &self,
        pyramid: &[Vec<Layer>],
        infos: &[OctaveInfo],
        kps: &[Keypoint2D],
    ) -> Vec<[f32; DESCRIPTOR_LEN]> {
        kps.par_iter()
            .map(|kp| {
                let info = &infos[kp.octave as usize];
                let layer = &pyramid[kp.octave as usize][kp.layer];
                let s = info.octave_scale();
                describe(layer, kp.x / s, kp.y / s, layer.sigma, kp.orientation)
            })
            .collect()
    }
}

/// True when `v` at `idx` beats all 26 neighbours across three DoG layers.
///
/// Written as explicit 3x3 sweeps rather than an index loop: the compiler keeps
/// the nine neighbours of each layer in registers this way, and this is the
/// innermost test of the whole detector.
#[inline]
fn is_extremum(prev: &[f32], cur: &[f32], next: &[f32], w: usize, idx: usize, v: f32) -> bool {
    let above = v > 0.0;
    let base = idx - w - 1;
    // The two outer layers: all nine neighbours count.
    for slice in [prev, next] {
        for k in 0..9usize {
            let n = slice[base + (k / 3) * w + (k % 3)];
            if above == (v <= n) {
                return false;
            }
        }
    }
    // The centre layer: all nine but the middle, which is `v` itself.
    for k in 0..9usize {
        if k == 4 {
            continue;
        }
        let n = cur[base + (k / 3) * w + (k % 3)];
        if above == (v <= n) {
            return false;
        }
    }
    true
}

/// Fit a 3D quadratic to the DoG around an extremum.
///
/// Returns `None` when the fit lands outside the voxel, when the fitted value
/// fails the contrast gate, or when the 2D Hessian says the point is
/// edge-like -- one curvature dominating the other, which pins the location
/// along a line rather than at a point.
#[allow(clippy::too_many_arguments)]
fn refine(
    prev: &[f32],
    cur: &[f32],
    next: &[f32],
    w: usize,
    c: usize,
    r: usize,
    v: f32,
    threshold: f32,
    edge_gate: f32,
    info: &OctaveInfo,
    dog_layer: usize,
) -> Option<Keypoint2D> {
    let idx = r * w + c;
    let gx = 0.5 * (cur[idx + 1] - cur[idx - 1]);
    let gy = 0.5 * (cur[idx + w] - cur[idx - w]);
    let gz = 0.5 * (next[idx] - prev[idx]);
    let h00 = cur[idx + 1] - 2.0 * v + cur[idx - 1];
    let h11 = cur[idx + w] - 2.0 * v + cur[idx - w];
    let h22 = next[idx] - 2.0 * v + prev[idx];
    let h01 = 0.25 * (cur[idx + w + 1] - cur[idx + w - 1] - cur[idx - w + 1] + cur[idx - w - 1]);
    let h02 = 0.25 * (next[idx + 1] - next[idx - 1] - prev[idx + 1] + prev[idx - 1]);
    let h12 = 0.25 * (next[idx + w] - next[idx - w] - prev[idx + w] + prev[idx - w]);

    // Solve H x = -g by the cofactor form, which needs no pivoting for a 3x3
    // symmetric matrix and gives the inverse entries directly.
    let det = h00 * (h11 * h22 - h12 * h12) - h01 * (h01 * h22 - h12 * h02)
        + h02 * (h01 * h12 - h11 * h02);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let m00 = h11 * h22 - h12 * h12;
    let m01 = h02 * h12 - h01 * h22;
    let m02 = h01 * h12 - h11 * h02;
    let m11 = h00 * h22 - h02 * h02;
    let m12 = h01 * h02 - h00 * h12;
    let m22 = h00 * h11 - h01 * h01;
    let ox = -(m00 * gx + m01 * gy + m02 * gz) * inv;
    let oy = -(m01 * gx + m11 * gy + m12 * gz) * inv;
    let oz = -(m02 * gx + m12 * gy + m22 * gz) * inv;
    if ox.abs() > 0.5 || oy.abs() > 0.5 || oz.abs() > 0.5 {
        // The true extremum is closer to another sample; that sample will be
        // tested on its own turn through the loop.
        return None;
    }

    // The linear term corrects the sampled value to the fitted extremum.
    let refined = v + 0.5 * (gx * ox + gy * oy + gz * oz);
    if refined.abs() < threshold {
        return None;
    }

    // Curvature-ratio gate. `trace^2 / det` is the ratio of the principal
    // curvatures without forming them: it is `(a+b)^2/(ab)`, which is large
    // exactly when one of `a`, `b` dominates.
    let trace = h00 + h11;
    let d = h00 * h11 - h01 * h01;
    if d <= 0.0 || trace * trace / d >= edge_gate {
        return None;
    }

    let s = info.octave_scale();
    Some(Keypoint2D {
        x: (c as f32 + ox) * s,
        y: (r as f32 + oy) * s,
        scale: info.layer_sigma(dog_layer) * s,
        orientation: 0.0,
        response: refined,
        octave: info.octave,
        layer: dog_layer,
    })
}

/// Orientation histogram peaks at `(cx, cy)`, in octave pixels.
///
/// The window is a Gaussian of `1.5 * sigma` and a radius of `3` of those, and
/// every sample is spread over two neighbouring bins so a single sample cannot
/// create a peak. Peaks are then parabolic-interpolated for sub-bin accuracy.
fn orientation_peaks(layer: &Layer, cx: f32, cy: f32, sigma: f32) -> Vec<f32> {
    let w = layer.width;
    let h = layer.height;
    let radius = (3.0 * 1.5 * sigma).round().max(1.0) as i32;
    let sigma_w = 1.5 * sigma;
    let two_sigma2 = 2.0 * sigma_w * sigma_w;
    let mut hist = [0.0f32; ORIENT_BINS];

    let icx = cx.round() as i32;
    let icy = cy.round() as i32;
    for dy in -radius..=radius {
        let y = icy + dy;
        if y < 1 || y >= h as i32 - 1 {
            continue;
        }
        for dx in -radius..=radius {
            let x = icx + dx;
            if x < 1 || x >= w as i32 - 1 {
                continue;
            }
            let i = (y as usize) * w + x as usize;
            let gx = layer.data[i + 1] - layer.data[i - 1];
            let gy = layer.data[i + w] - layer.data[i - w];
            let mag = (gx * gx + gy * gy).sqrt();
            if mag == 0.0 {
                continue;
            }
            let mut ang = gy.atan2(gx);
            if ang < 0.0 {
                ang += std::f32::consts::TAU;
            }
            let weight = (-((dx * dx + dy * dy) as f32) / two_sigma2).exp();
            let bin = ang * (ORIENT_BINS as f32) / std::f32::consts::TAU;
            let b0 = bin.floor();
            let frac = bin - b0;
            let b0 = b0 as usize % ORIENT_BINS;
            hist[b0] += mag * weight * (1.0 - frac);
            hist[(b0 + 1) % ORIENT_BINS] += mag * weight * frac;
        }
    }

    // Smooth once, so an isolated sample cannot be a local maximum on its own.
    let mut smooth = [0.0f32; ORIENT_BINS];
    for i in 0..ORIENT_BINS {
        smooth[i] =
            (hist[(i + ORIENT_BINS - 1) % ORIENT_BINS] + hist[i] + hist[(i + 1) % ORIENT_BINS])
                / 3.0;
    }
    let peak = smooth.iter().cloned().fold(0.0f32, f32::max);
    if peak <= 0.0 {
        return Vec::new();
    }
    let gate = ORIENT_PEAK_RATIO * peak;
    let mut out = Vec::new();
    for i in 0..ORIENT_BINS {
        let v = smooth[i];
        if v < gate {
            continue;
        }
        let prev = smooth[(i + ORIENT_BINS - 1) % ORIENT_BINS];
        let next = smooth[(i + 1) % ORIENT_BINS];
        if v <= prev || v <= next {
            continue;
        }
        let denom = prev - 2.0 * v + next;
        let shift = if denom.abs() > 1e-12 {
            (0.5 * (prev - next) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        out.push((i as f32 + shift) * std::f32::consts::TAU / ORIENT_BINS as f32);
    }
    out
}

/// Build the 128-element descriptor for a keypoint.
///
/// The window is a `4 x 4` grid of cells, each `3 * sigma` pixels on a side,
/// rotated into the keypoint's frame. Every sample in it contributes its
/// gradient to the eight orientation bins of the cells it overlaps, weighted
/// by a Gaussian of `2 * hist_width` -- half the window, Lowe's rule. The
/// trilinear spread is what makes the descriptor change *continuously* as a
/// keypoint shifts by a fraction of a pixel; rounding a sample to one cell
/// would make it jump.
fn describe(
    layer: &Layer,
    cx: f32,
    cy: f32,
    sigma: f32,
    orientation: f32,
) -> [f32; DESCRIPTOR_LEN] {
    let mut desc = [0.0f32; DESCRIPTOR_LEN];
    let w = layer.width;
    let h = layer.height;
    let hist_width = DESC_CELL_SIGMAS * sigma;
    // Half the diagonal of the rotated window: every sample of the unrotated
    // square that could land inside after rotation is within this.
    let radius = (hist_width * (DESC_CELLS as f32 + 1.0) * std::f32::consts::SQRT_2 * 0.5)
        .ceil()
        .max(1.0) as i32;
    let sigma_w = 2.0 * hist_width;
    let two_ws2 = 2.0 * sigma_w * sigma_w;
    let (sin_a, cos_a) = orientation.sin_cos();
    // Cell coordinate of the keypoint: the centre of cell (1.5, 1.5), which
    // puts the grid's extent at [-0.5, 3.5].
    let centre = DESC_CELLS as f32 * 0.5 - 0.5;

    let icx = cx.round() as i32;
    let icy = cy.round() as i32;
    for dy in -radius..=radius {
        let y = icy + dy;
        if y < 1 || y >= h as i32 - 1 {
            continue;
        }
        for dx in -radius..=radius {
            let x = icx + dx;
            if x < 1 || x >= w as i32 - 1 {
                continue;
            }
            // Rotate the offset into the keypoint's frame, then express it in
            // cells. The gradient is rotated by the same amount, which is what
            // makes the descriptor invariant to image rotation.
            let fx = dx as f32;
            let fy = dy as f32;
            let cxf = (cos_a * fx + sin_a * fy) / hist_width + centre;
            let cyf = (-sin_a * fx + cos_a * fy) / hist_width + centre;
            if cxf <= -1.0 || cyf <= -1.0 || cxf >= DESC_CELLS as f32 || cyf >= DESC_CELLS as f32 {
                continue;
            }
            let i = (y as usize) * w + x as usize;
            let gx = layer.data[i + 1] - layer.data[i - 1];
            let gy = layer.data[i + w] - layer.data[i - w];
            let mag = (gx * gx + gy * gy).sqrt();
            if mag == 0.0 {
                continue;
            }
            let grx = cos_a * gx + sin_a * gy;
            let gry = -sin_a * gx + cos_a * gy;
            let mut ang = gry.atan2(grx);
            if ang < 0.0 {
                ang += std::f32::consts::TAU;
            }
            let weight = (-(fx * fx + fy * fy) / two_ws2).exp() * mag;
            let bin = ang * (DESC_BINS as f32) / std::f32::consts::TAU;
            scatter(&mut desc, cxf, cyf, bin, weight);
        }
    }

    // Normalise, clamp the strongest components and renormalise. The clamp
    // stops one dominant gradient from drowning the rest, and the two
    // normalisations together remove any linear illumination change.
    let norm = desc.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for v in desc.iter_mut() {
            *v *= inv;
        }
    }
    for v in desc.iter_mut() {
        if *v > 0.2 {
            *v = 0.2;
        }
    }
    let norm = desc.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for v in desc.iter_mut() {
            *v *= inv;
        }
    }
    desc
}

/// Add `weight` at continuous cell coordinate `(cxf, cyf)` and continuous
/// orientation bin `bin`, trilinearly.
fn scatter(desc: &mut [f32; DESCRIPTOR_LEN], cxf: f32, cyf: f32, bin: f32, weight: f32) {
    let cx0 = cxf.floor();
    let cy0 = cyf.floor();
    let fx = cxf - cx0;
    let fy = cyf - cy0;
    let b0f = bin.floor();
    let fb = bin - b0f;
    let (cx0, cy0, b0) = (cx0 as i32, cy0 as i32, b0f as i32);
    for (dx, wx) in [(0i32, 1.0 - fx), (1, fx)] {
        let cxi = cx0 + dx;
        if cxi < 0 || cxi >= DESC_CELLS as i32 {
            continue;
        }
        for (dy, wy) in [(0i32, 1.0 - fy), (1, fy)] {
            let cyi = cy0 + dy;
            if cyi < 0 || cyi >= DESC_CELLS as i32 {
                continue;
            }
            let cell = (cyi as usize * DESC_CELLS + cxi as usize) * DESC_BINS;
            for (db, wb) in [(0i32, 1.0 - fb), (1, fb)] {
                let b = (b0 + db).rem_euclid(DESC_BINS as i32) as usize;
                desc[cell + b] += weight * wx * wy * wb;
            }
        }
    }
}

/// Match two descriptor sets by the ratio test, returning `(ref, tar)` index
/// pairs.
///
/// One pass per reference keypoint over every target keypoint, tracking the two
/// smallest squared distances. Parallel over the reference keypoints; the inner
/// loop is a plain sum of squares over contiguous `f32`, which is the shape
/// LLVM vectorises best.
/// Number of reference descriptors handled per cache block by the vector path.
///
/// The loop below walks the reference in blocks and streams the whole target
/// set once per block, so the target set stays resident instead of being
/// re-read from memory for every single reference descriptor. 256 leaves the
/// running best-two arrays at 2 KB, well inside L1, while the block loop
/// overhead stays negligible.
const MATCH_REF_BLOCK: usize = 256;

/// Brute-force k-nearest with a ratio test, returning `(ref_index, tar_index)`
/// in increasing reference order.
///
/// # Why brute force
///
/// `9305 x 8990` descriptors at 128 dimensions is 10.7 G multiply-adds. That
/// sounds like a lot and is not: measured on this machine the whole problem
/// runs in 66 ms, which is faster than building the index an approximate
/// search would need, and it removes FLANN's run-to-run variation -- which
/// matters here because it is exactly what the original implementation comparison measures.
///
/// # What makes it fast
///
/// Two things, measured separately (see [`crate::sift2d`] module docs for the
/// table):
///
/// * **AVX2 over the 128 dimensions**, four accumulators deep so the FMA
///   dependency chain is not the limit. This alone is 4.9x.
/// * **Blocking the reference set**, so the target descriptors are re-read
///   from cache rather than from memory. Another 1.1x on top.
///
/// The obvious further trick -- using `d^2 = |a|^2 + |b|^2 - 2 a.b` to replace
/// a subtract plus an FMA with a single dot product -- was tried and is
/// *slower* (82 ms vs 76 ms), because the extra `|b|^2` lookup costs more than
/// the saved subtract. It also loses precision exactly where it matters, when
/// `d` is small. It is not used.
pub fn match_features(
    ref_desc: &[[f32; DESCRIPTOR_LEN]],
    tar_desc: &[[f32; DESCRIPTOR_LEN]],
    ratio: f32,
) -> Vec<(usize, usize)> {
    if ref_desc.is_empty() || tar_desc.is_empty() {
        return Vec::new();
    }
    let ratio2 = ratio * ratio;
    #[cfg(target_arch = "x86_64")]
    {
        // The kernel below is written for 128 dimensions, four vectors of
        // eight. `DESCRIPTOR_LEN` is a compile-time constant that happens to
        // be 128; the check keeps this honest if the descriptor is ever
        // reshaped.
        if DESCRIPTOR_LEN == 128 && hicorr_core::simd::has_avx2_fma() {
            return unsafe { match_avx2(ref_desc, tar_desc, ratio2) };
        }
    }
    match_scalar(ref_desc, tar_desc, ratio2)
}

/// The portable path, and the reference the vector path is tested against.
fn match_scalar(
    ref_desc: &[[f32; DESCRIPTOR_LEN]],
    tar_desc: &[[f32; DESCRIPTOR_LEN]],
    ratio2: f32,
) -> Vec<(usize, usize)> {
    ref_desc
        .par_iter()
        .enumerate()
        .filter_map(|(i, a)| {
            let (mut d0, mut d1) = (f32::INFINITY, f32::INFINITY);
            let mut j0 = 0usize;
            for (j, b) in tar_desc.iter().enumerate() {
                let mut d = 0.0f32;
                for k in 0..DESCRIPTOR_LEN {
                    let t = a[k] - b[k];
                    d += t * t;
                }
                if d < d0 {
                    d1 = d0;
                    d0 = d;
                    j0 = j;
                } else if d < d1 {
                    d1 = d;
                }
            }
            (d0 < ratio2 * d1).then_some((i, j0))
        })
        .collect()
}

/// Squared Euclidean distance between two 128-float descriptors, AVX2.
///
/// # Safety
///
/// Both pointers must be valid for 128 consecutive `f32` reads. Every caller
/// passes a `&[f32; 128]`, so this holds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn distance_avx2(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    // Four accumulators rather than one: a single accumulator would make the
    // FMA latency, not the throughput, the limit.
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut k = 0isize;
    while k < 128 {
        let t0 = _mm256_sub_ps(_mm256_loadu_ps(a.offset(k)), _mm256_loadu_ps(b.offset(k)));
        let t1 = _mm256_sub_ps(
            _mm256_loadu_ps(a.offset(k + 8)),
            _mm256_loadu_ps(b.offset(k + 8)),
        );
        let t2 = _mm256_sub_ps(
            _mm256_loadu_ps(a.offset(k + 16)),
            _mm256_loadu_ps(b.offset(k + 16)),
        );
        let t3 = _mm256_sub_ps(
            _mm256_loadu_ps(a.offset(k + 24)),
            _mm256_loadu_ps(b.offset(k + 24)),
        );
        acc0 = _mm256_fmadd_ps(t0, t0, acc0);
        acc1 = _mm256_fmadd_ps(t1, t1, acc1);
        acc2 = _mm256_fmadd_ps(t2, t2, acc2);
        acc3 = _mm256_fmadd_ps(t3, t3, acc3);
        k += 32;
    }
    let s = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let hi = _mm256_extractf128_ps(s, 1);
    let lo = _mm256_castps256_ps128(s);
    let q = _mm_add_ps(lo, hi);
    let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
    let q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 1));
    _mm_cvtss_f32(q)
}

/// AVX2 ratio matching, blocked over the reference set.
///
/// # Safety
///
/// Only called when the CPU reports AVX2+FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn match_avx2(
    ref_desc: &[[f32; DESCRIPTOR_LEN]],
    tar_desc: &[[f32; DESCRIPTOR_LEN]],
    ratio2: f32,
) -> Vec<(usize, usize)> {
    let blocks: Vec<Vec<(usize, usize)>> = ref_desc
        .par_chunks(MATCH_REF_BLOCK)
        .enumerate()
        .map(|(blk, chunk)| {
            let base = blk * MATCH_REF_BLOCK;
            // Running best and second-best per reference descriptor in the
            // block, plus the index behind the best. All three are indexed by
            // position within the block, so they stay in L1.
            let mut d0 = vec![f32::INFINITY; chunk.len()];
            let mut d1 = vec![f32::INFINITY; chunk.len()];
            let mut j0 = vec![0usize; chunk.len()];
            for (j, b) in tar_desc.iter().enumerate() {
                let bp = b.as_ptr();
                for (i, a) in chunk.iter().enumerate() {
                    let d = distance_avx2(a.as_ptr(), bp);
                    if d < d0[i] {
                        d1[i] = d0[i];
                        d0[i] = d;
                        j0[i] = j;
                    } else if d < d1[i] {
                        d1[i] = d;
                    }
                }
            }
            d0.iter()
                .zip(d1.iter())
                .zip(j0.iter())
                .enumerate()
                .filter_map(|(i, ((&a, &b), &j))| (a < ratio2 * b).then_some((base + i, j)))
                .collect()
        })
        .collect();
    // `par_chunks` collects in order, so the concatenation keeps the reference
    // indices increasing -- the same order the scalar path produces.
    blocks.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic speckle field: band-limited noise, which is what SIFT
    /// wants -- plenty of blobs at several scales, no straight edges.
    fn speckle(w: usize, h: usize, seed: u32) -> Image2D {
        let mut state = seed | 1;
        let mut rand = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / 16_777_216.0
        };
        let mut field = vec![0.0f32; w * h];
        for v in field.iter_mut() {
            *v = rand();
        }
        let mut img = Image2D::from_vec(w, h, field).unwrap();
        // Three smoothing passes turn white noise into blobs a few pixels wide.
        for _ in 0..3 {
            let src = img.as_slice().to_vec();
            for r in 1..h - 1 {
                for c in 1..w - 1 {
                    let mut s = 0.0;
                    for dr in 0..3 {
                        for dc in 0..3 {
                            s += src[(r + dr - 1) * w + c + dc - 1];
                        }
                    }
                    *img.at_mut(r, c) = s / 9.0;
                }
            }
        }
        let (lo, hi) = img.min_max();
        let span = (hi - lo).max(1e-6);
        img.map_in_place(|v| (v - lo) / span * 255.0);
        img
    }

    #[test]
    fn a_descriptor_is_unit_norm() {
        let img = speckle(160, 160, 7);
        let f = Sift2D::new().detect(&img);
        assert!(!f.is_empty(), "no keypoints in a speckle field");
        for d in &f.descriptors {
            let n: f32 = d.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((n - 1.0).abs() < 1e-4, "descriptor norm {n}");
            assert!(d.iter().all(|&v| v >= 0.0), "a component went negative");
            // The clamp at 0.2 is applied *before* the final renormalisation, so
            // it does not bound the stored values from above -- renormalising
            // scales the clamped peak straight back up past 0.2 whenever the
            // clamp bit at all.  What is guaranteed is the other direction: the
            // peak is always at least the clamp threshold, with equality only
            // when nothing needed clamping.  Asserting `<= 0.2` here would be
            // asserting that the clamp is a no-op.
            let peak = d.iter().cloned().fold(0.0f32, f32::max);
            assert!(
                peak >= 0.2 - 1e-6,
                "peak {peak} fell below the clamp threshold, so the clamp and \
                 renormalisation cannot both have run"
            );
        }
    }

    #[test]
    fn keypoints_land_inside_the_image() {
        let (w, h) = (200usize, 140usize);
        let img = speckle(w, h, 11);
        let f = Sift2D::new().detect(&img);
        assert!(f.len() > 20, "only {} keypoints", f.len());
        for kp in &f.keypoints {
            assert!(kp.x >= 0.0 && kp.x < w as f32, "x = {}", kp.x);
            assert!(kp.y >= 0.0 && kp.y < h as f32, "y = {}", kp.y);
            assert!(kp.scale > 0.0);
            assert!(kp.response.is_finite());
        }
    }

    #[test]
    fn an_identical_pair_matches_everything() {
        let img = speckle(180, 180, 23);
        let s = Sift2D::new();
        let m = s.compute(&img, &img);
        // With no change at all, the ratio test has no reason to reject: the
        // nearest neighbour is at distance zero.
        assert_eq!(m.len(), m.ref_features.len());
        assert!(m.len() > 20, "only {} matches", m.len());
        for (a, b) in m.ref_points.iter().zip(&m.tar_points) {
            assert_eq!(a.x, b.x);
            assert_eq!(a.y, b.y);
        }
    }

    /// The ratio test must actually reject: a pair of unrelated images should
    /// produce far fewer matches than either image has keypoints.
    #[test]
    fn unrelated_images_barely_match() {
        let a = speckle(180, 180, 31);
        let b = speckle(180, 180, 37);
        let m = Sift2D::new().compute(&a, &b);
        let n = m.ref_features.len().min(m.tar_features.len());
        assert!(n > 20);
        assert!(
            m.len() * 2 < n,
            "{} matches out of {n} keypoints is not a rejection",
            m.len()
        );
    }

    /// Shifting the image by a whole number of pixels must leave the
    /// descriptors unchanged and move the keypoints by exactly that shift.
    #[test]
    fn a_pure_translation_moves_keypoints_by_the_shift() {
        let (w, h) = (200usize, 200usize);
        let src = speckle(w, h, 41);
        let (dx, dy) = (6i32, -4i32);
        let mut shifted = vec![0.0f32; w * h];
        for r in 0..h as i32 {
            for c in 0..w as i32 {
                let (sr, sc) = (r - dy, c - dx);
                if sr >= 0 && sr < h as i32 && sc >= 0 && sc < w as i32 {
                    shifted[(r * w as i32 + c) as usize] =
                        src.as_slice()[(sr * w as i32 + sc) as usize];
                }
            }
        }
        let tar = Image2D::from_vec(w, h, shifted).unwrap();
        let s = Sift2D::new();
        let m = s.compute(&src, &tar);
        assert!(m.len() > 20, "only {} matches under a translation", m.len());
        let mut errors: Vec<f32> = m
            .ref_points
            .iter()
            .zip(&m.tar_points)
            .map(|(a, b)| {
                ((b.x - a.x - dx as f32).powi(2) + (b.y - a.y - dy as f32).powi(2)).sqrt()
            })
            .collect();
        errors.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = errors[errors.len() / 2];
        assert!(median < 0.6, "median translation error {median} px");
    }

    #[test]
    fn matching_respects_the_ratio() {
        let img = speckle(140, 140, 53);
        let f = Sift2D::new().detect(&img);
        let strict = match_features(&f.descriptors, &f.descriptors, 0.5);
        let loose = match_features(&f.descriptors, &f.descriptors, 0.99);
        assert!(strict.len() <= loose.len());
    }

    #[test]
    fn a_tiny_image_is_refused_rather_than_panicking() {
        let img = Image2D::from_vec(4, 4, vec![0.0; 16]).unwrap();
        let f = Sift2D::new().detect(&img);
        assert!(f.is_empty());
    }

    #[test]
    fn a_flat_image_yields_nothing() {
        let img = Image2D::from_vec(120, 120, vec![128.0; 120 * 120]).unwrap();
        let f = Sift2D::new().detect(&img);
        assert!(
            f.is_empty(),
            "a constant image produced {} keypoints",
            f.len()
        );
    }

    #[test]
    fn n_features_caps_the_count_and_spreads_the_choice() {
        let img = speckle(180, 180, 67);
        let all = Sift2D::new().detect(&img);
        assert!(all.len() > 40);
        let cfg = Sift2DConfig {
            n_features: 20,
            ..Sift2DConfig::default()
        };
        let few = Sift2D::with_config(cfg).detect(&img);
        assert_eq!(few.len(), 20);
        assert_eq!(few.descriptors.len(), 20);

        // Spread, not clustered. The old rule kept the twenty strongest responses
        // and this test asserted exactly that; the rule is now "the strongest in
        // each of an 8 x 8 grid", because the caller fits an affine guess over
        // the whole frame and a cluster in one bright corner is worse than half
        // as many points spread out. Measured on a 2448 x 2048 speckle pair, the
        // global rule dropped the frame's match rate from 2248 to 830.
        //
        // So the assertion is about extent: the kept points have to reach across
        // most of the image, which a top-N by response does not guarantee.
        let (mut x0, mut x1, mut y0, mut y1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for k in &few.keypoints {
            x0 = x0.min(k.x);
            x1 = x1.max(k.x);
            y0 = y0.min(k.y);
            y1 = y1.max(k.y);
        }
        let (w, h) = img.dims();
        assert!(
            x1 - x0 > w as f32 * 0.6 && y1 - y0 > h as f32 * 0.6,
            "kept points span {:.0} x {:.0} of {w} x {h}",
            x1 - x0,
            y1 - y0
        );
    }

    /// Deterministic unit-norm descriptors, spread out enough that the
    /// nearest and second-nearest are never near-ties.
    fn descriptors(n: usize, seed: u64) -> Vec<[f32; DESCRIPTOR_LEN]> {
        let mut s = seed | 1;
        let mut rand = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f32 / 9_007_199_254_740_992.0
        };
        (0..n)
            .map(|_| {
                let mut d = [0.0f32; DESCRIPTOR_LEN];
                for v in d.iter_mut() {
                    *v = rand() - 0.5;
                }
                let norm: f32 = d.iter().map(|v| v * v).sum::<f32>().sqrt();
                for v in d.iter_mut() {
                    *v /= norm;
                }
                d
            })
            .collect()
    }

    /// The AVX2 matcher sums the 128 dimensions in a different order from the
    /// scalar one, so the two are not bit-identical. They must still pick the
    /// same neighbour for every reference descriptor: a difference here would
    /// mean the vector path is misreading the descriptor layout, which is the
    /// one failure mode that would otherwise pass every other test.
    #[test]
    fn the_vector_matcher_agrees_with_the_scalar_one() {
        let a = descriptors(700, 0x9E37_79B9_7F4A_7C15);
        let b = descriptors(900, 0xBF58_476D_1CE4_E5B9);
        for ratio in [0.6f32, 0.8, 0.95] {
            let scalar = match_scalar(&a, &b, ratio * ratio);
            let vector = match_features(&a, &b, ratio);
            assert_eq!(
                scalar,
                vector,
                "ratio {ratio}: scalar {} pairs, vector {} pairs",
                scalar.len(),
                vector.len()
            );
        }
        // A block boundary is the other place a vector implementation can go
        // wrong, so exercise a set that is not a whole number of blocks.
        assert!(
            a.len() % MATCH_REF_BLOCK != 0,
            "test should straddle a block edge"
        );
        let tiny = descriptors(MATCH_REF_BLOCK + 1, 7);
        assert_eq!(
            match_scalar(&tiny, &b, 0.8 * 0.8),
            match_features(&tiny, &b, 0.8)
        );
    }

    #[test]
    fn matching_an_empty_set_is_empty() {
        let a = descriptors(4, 1);
        assert!(match_features(&[], &a, 0.8).is_empty());
        assert!(match_features(&a, &[], 0.8).is_empty());
    }
}
