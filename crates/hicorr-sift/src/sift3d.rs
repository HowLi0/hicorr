//! 3D SIFT -- Rister et al., *Volumetric image registration from invariant
//! keypoints*, IEEE TIP 26(10), 2017.
//!
//! # Relationship to the 2D implementation
//!
//! Almost nothing is shared with [`Sift2D`](crate::sift2d), and that is the
//! paper's fault rather than a shortcut here: the 3D method uses a 26-neighbour
//! DoG test instead of 8, an orientation taken from the *structure tensor*'s
//! eigenvectors instead of a histogram of gradient angles, and a descriptor
//! built on the 12 vertices of an icosahedron instead of 8 compass directions.
//! Only the scale-space machinery in [`gaussian`] is common.
//!
//! # The coordinate systems, and why there are three
//!
//! This is the part that has to be stated up front, because getting it wrong
//! produces keypoints that look plausible and match nothing.
//!
//! | Space | Units | Used for |
//! |---|---|---|
//! | layer voxels | voxels of the current octave | every loop bound and index |
//! | physical | `unit[a]` per voxel, e.g. mm | every distance, weight and gradient |
//! | original volume | voxels of octave 0 | `coor_img`, the value a caller sees |
//!
//! The octave's `unit` doubles with every decimation, so a physical distance is
//! `(index difference) * unit`. Because the pyramid is built by *decimating*
//! rather than resampling, `coor_img = coor_layer * 2^octave` is exact.
//!
//! # Divergences from the original implementation
//!
//! # The extremum test
//!
//! The one that matters. the original implementation's `detectExtrema` compares a DoG sample
//! against its **six face neighbours** and the sample at the same position in
//! the two adjacent layers -- eight in total. Rister et al. specify all 26
//! across the three layers, which is the default here. See
//! [`ExtremumNeighbourhood`] for the measured consequences and for how to ask
//! for the original implementation's.
//!
//! The rest are cases where the original implementation's behaviour is wrong rather than merely
//! different, and all are no-ops on a volume with cubic voxels -- which is every
//! volume the original implementation examples use, so nothing observable changes there.
//!
//! * **The physical unit really scales the blur.** the original implementation's
//!   `SIFT3D::gaussianBlur` stretches the kernel *radius* by
//!   `unit_max / unit[axis]` but leaves sigma alone, so on an anisotropically
//!   sampled volume the blur comes out isotropic in voxels and therefore an
//!   ellipsoid in space. Here the sigma scales, which is what makes the blur a
//!   sphere. Its *pyramid* is nonetheless correct -- see
//!   [`gaussian::anisotropic_3d_kernels`] for why, which is subtler than it
//!   looks.
//! * **`assign_orientation` divides by `unit[1]`.** the original implementation multiplies:
//!   `y_max = ceil(cy + window_radius * unit[1])` where the x and z bounds
//!   divide. With `unit[1] = 2` that is a window four times too wide, so the
//!   orientation of every keypoint in an anisotropically sampled volume is
//!   computed from the wrong neighbourhood.
//! * **The descriptor's trilinear weights use `floor`, not truncation.**
//!   The original implementation computes `local_x = (int)subregion_coor.x + dx` while deriving the
//!   fraction as `subregion_coor.x - floor(...)`. For a negative coordinate --
//!   and a quarter of the sphere's samples have one -- truncation and `floor`
//!   differ by one, so the two halves of the weight land on the wrong cells.
//!   The set of contributing cells is the same either way, so this is a weight
//!   error rather than a structural one, but it is still wrong.
//! * **`monodirectional_match` reads past its own arrays.** the original implementation scans
//!   `kp_matches[j + 1]` for `j` up to `matched_amount - 1` and can leave the
//!   last many-to-one group's length unrecorded, so it reads one element past
//!   the end and then indexes `mto_tar_amount[i]` out of bounds. The elimination
//!   rule is reproduced here; the out-of-bounds read is not.
//!
//! # What this was validated against
//!
//! The original implementation's own DVC example: the `Torus_ref.tif` / `Torus_def.tif` pair
//! (970 x 300 x 613) and the 16846 matched keypoints its `SIFT3D` produced from
//! them. On a 320 x 300 x 320 crop containing 1258 of those pairs:
//!
//! | | `Eight` (the original implementation's) | `TwentySix` (default) |
//! |---|---|---|
//! | keypoints in the crop | 15395 | 3338 |
//! | the original implementation's keypoints reproduced within 1 voxel | 63.7% | 22.0% |
//! | reference pairs reproduced | 64.9% | 16.1% |
//! | target-side disagreement on those | median 0.000 | median 0.000 |
//! | detection time | 24.8 s | 7.8 s |
//!
//! The reproduced pairs land on *exactly* the same target voxel, which is the
//! result that says the matching and the coordinate conventions are right. The
//! recall gap is not a quality gap: `Eight` admits any voxel on a monotone
//! diagonal ridge, so it emits 4.6x as many features, of which 23.8% have a
//! near-duplicate within 2 voxels against 4.4% for `TwentySix`.
//!
//! Run `cargo run --release --example sift_torus` to reproduce the table.

use hicorr_core::image::Image3D;
use hicorr_core::point::Point3D;
use rayon::prelude::*;

use crate::gaussian;

/// Elements in a 3D descriptor: `4^3` cells of 12 icosahedron bins.
pub const DESC3D_LEN: usize = 768;

/// Cells along each axis of the descriptor's subregion.
const DESC3D_CELLS: usize = 4;
/// Bins per cell: one per icosahedron vertex.
const DESC3D_BINS: usize = 12;
/// Gap kept between any window and the volume boundary, in voxels.
const IMG_BORDER: i64 = 1;

/// The 12 vertices of a regular icosahedron, unit length.
///
/// `0.850651` is `sqrt((5 + sqrt(5)) / 10)` and `0.525731` is `sqrt((5 - sqrt(5)) / 10)`;
/// the two are perpendicular by construction.
#[rustfmt::skip]
const ICO_VERTEX: [[f32; 3]; 12] = [
    [ 0.000000,  0.525731,  0.850651],  // 0
    [ 0.000000, -0.525731,  0.850651],  // 1
    [ 0.000000,  0.525731, -0.850651],  // 2
    [ 0.000000, -0.525731, -0.850651],  // 3
    [ 0.525731,  0.850651,  0.000000],  // 4
    [-0.525731,  0.850651,  0.000000],  // 5
    [ 0.525731, -0.850651,  0.000000],  // 6
    [-0.525731, -0.850651,  0.000000],  // 7
    [ 0.850651,  0.000000,  0.525731],  // 8
    [-0.850651,  0.000000,  0.525731],  // 9
    [ 0.850651,  0.000000, -0.525731],  // 10
    [-0.850651,  0.000000, -0.525731],  // 11
];

/// The 20 triangles, each as three indices into [`ICO_VERTEX`].
///
/// The winding is not used -- the barycentric test accepts a ray hitting either
/// face -- but the vertex indices are: they are the three descriptor bins a
/// sample contributes to, so a transposed or reordered entry would silently
/// scramble the descriptor.
#[rustfmt::skip]
const ICO_TRIANGLE: [[usize; 3]; 20] = [
    [ 1,  0,  8], [ 8,  0,  4], [ 4,  0,  5], [ 5,  0,  9], [ 9,  0,  1],
    [ 6,  1,  8], [ 6,  8, 10], [10,  8,  4], [10,  4,  2], [ 2,  4,  5],
    [ 2,  5, 11], [11,  5,  9], [11,  9,  7], [ 7,  9,  1], [ 7,  1,  6],
    [ 6,  3,  7], [ 7,  3, 11], [11,  3,  2], [ 2,  3, 10], [10,  3,  6],
];

/// Knobs, with the same names and defaults as the original implementation's `Sift3dConfig`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sift3DConfig {
    /// Layers per octave. Also sets the scale step `2^(1/n)`.
    pub n_octave_layers: usize,
    /// Stop decimating once the shortest side would fall below this.
    pub min_dimension: usize,
    /// A DoG voxel is a candidate only if `|v| >= alpha * max|DoG|` in its layer.
    pub alpha: f32,
    /// Reject a keypoint whose structure tensor has two comparable eigenvalues.
    pub beta: f32,
    /// Reject a keypoint whose gradient is not aligned with either of the two
    /// principal directions. Stored as a cosine, so larger is stricter.
    pub gamma: f32,
    /// Assumed blur already present in the input volume.
    pub sigma_source: f32,
    /// Blur of the pyramid's base layer.
    pub sigma_base: f32,
    /// Reject a keypoint whose weighted mean gradient is smaller than this.
    pub gradient_threshold: f32,
    /// Clamp applied between the descriptor's two normalisations.
    pub truncate_threshold: f32,
    /// Which neighbours a DoG sample has to beat. See
    /// [`ExtremumNeighbourhood`]; the default is the paper's 26.
    pub extremum_neighbourhood: ExtremumNeighbourhood,
}

impl Default for Sift3DConfig {
    fn default() -> Self {
        Self {
            n_octave_layers: 3,
            min_dimension: 8,
            alpha: 0.1,
            beta: 0.9,
            gamma: 0.4,
            sigma_source: 1.15,
            sigma_base: 1.6,
            gradient_threshold: 1e-10,
            // The original implementation: 0.2 * 128 / 768, i.e. the 2D clamp rescaled by the
            // ratio of descriptor lengths.
            truncate_threshold: 0.2 * 128.0 / 768.0,
            extremum_neighbourhood: ExtremumNeighbourhood::TwentySix,
        }
    }
}

/// One detected feature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Keypoint3D {
    /// Position in the octave's own voxel units.
    pub coor_layer: Point3D,
    /// Position in the original volume's voxel units -- what a caller uses.
    pub coor_img: Point3D,
    pub octave: usize,
    /// Layer within the octave.
    pub layer: usize,
    pub scale: f32,
    /// Rows are the keypoint frame's axes, expressed in physical directions:
    /// row 0 and row 1 are the two largest structure-tensor eigenvectors with
    /// their signs fixed against the gradient, row 2 is their cross product.
    pub rotation: [[f32; 3]; 3],
}

impl Keypoint3D {
    /// Rotate a physical vector into the keypoint's frame.
    fn rotate(&self, v: [f32; 3]) -> [f32; 3] {
        let r = &self.rotation;
        [
            r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
            r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
            r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
        ]
    }
}

/// Everything [`Sift3D::detect`] produces for one volume.
#[derive(Debug, Clone, Default)]
pub struct Features3D {
    pub keypoints: Vec<Keypoint3D>,
    /// `descriptors[i]` belongs to `keypoints[i]`.
    pub descriptors: Vec<[f32; DESC3D_LEN]>,
}

impl Features3D {
    pub fn len(&self) -> usize {
        self.keypoints.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keypoints.is_empty()
    }
}

/// Corresponding points found between two volumes.
#[derive(Debug, Clone, Default)]
pub struct MatchedKeypoints3D {
    pub ref_points: Vec<Point3D>,
    pub tar_points: Vec<Point3D>,
    pub ref_index: Vec<usize>,
    pub tar_index: Vec<usize>,
    pub ref_features: Features3D,
    pub tar_features: Features3D,
}

impl MatchedKeypoints3D {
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
    /// `[dim_x, dim_y, dim_z]`
    dim: [usize; 3],
    /// Physical size of one voxel step on each axis.
    unit: [f32; 3],
    octave: usize,
    scale: f32,
    /// Largest `|DoG|` in the layer, used as the contrast gate's denominator.
    max_abs: f32,
}

/// 3D SIFT detector and matcher.
#[derive(Debug, Clone)]
pub struct Sift3D {
    config: Sift3DConfig,
    matching_ratio: f32,
    physical_unit: [f32; 3],
}

impl Default for Sift3D {
    fn default() -> Self {
        Self::new()
    }
}

impl Sift3D {
    pub fn new() -> Self {
        Self {
            config: Sift3DConfig::default(),
            matching_ratio: 0.85,
            physical_unit: [1.0, 1.0, 1.0],
        }
    }

    pub fn with_config(config: Sift3DConfig) -> Self {
        Self {
            config,
            ..Self::new()
        }
    }

    pub fn config(&self) -> Sift3DConfig {
        self.config
    }

    pub fn set_config(&mut self, config: Sift3DConfig) {
        self.config = config;
    }

    pub fn physical_unit(&self) -> [f32; 3] {
        self.physical_unit
    }

    /// Set the physical size of one voxel step on each axis.
    ///
    /// Unlike the original implementation's, this genuinely changes the scale space: the blur is
    /// made isotropic in physical units, so an anisotropic volume gets an
    /// anisotropic kernel.
    pub fn set_physical_unit(&mut self, unit: [f32; 3]) {
        self.physical_unit = unit;
    }

    pub fn matching_ratio(&self) -> f32 {
        self.matching_ratio
    }

    pub fn set_matching_ratio(&mut self, r: f32) {
        self.matching_ratio = r;
    }

    // -----------------------------------------------------------------------
    // Top level
    // -----------------------------------------------------------------------

    /// Detect keypoints and build their descriptors.
    pub fn detect(&self, vol: &Image3D) -> Features3D {
        let pyramid = self.build_pyramid(vol);
        let dog = build_dog_pyramid(&pyramid, self.config.n_octave_layers);
        let candidates = self.detect_extrema(&dog);
        let keypoints = self.assign_orientation(candidates, &pyramid);
        let descriptors = self.construct_descriptors(&keypoints, &pyramid);
        Features3D {
            keypoints,
            descriptors,
        }
    }

    /// Detect in both volumes and match them.
    pub fn compute(&self, ref_vol: &Image3D, tar_vol: &Image3D) -> MatchedKeypoints3D {
        let (ref_features, tar_features) =
            rayon::join(|| self.detect(ref_vol), || self.detect(tar_vol));
        let pairs = monodirectional_match(
            &ref_features.descriptors,
            &tar_features.descriptors,
            self.matching_ratio,
        );
        let mut out = MatchedKeypoints3D {
            ref_points: Vec::with_capacity(pairs.len()),
            tar_points: Vec::with_capacity(pairs.len()),
            ref_index: Vec::with_capacity(pairs.len()),
            tar_index: Vec::with_capacity(pairs.len()),
            ref_features,
            tar_features,
        };
        for (i, j) in pairs {
            out.ref_points.push(out.ref_features.keypoints[i].coor_img);
            out.tar_points.push(out.tar_features.keypoints[j].coor_img);
            out.ref_index.push(i);
            out.tar_index.push(j);
        }
        out
    }

    // -----------------------------------------------------------------------
    // Scale space
    // -----------------------------------------------------------------------

    /// Gaussian pyramid, flattened across octaves.
    ///
    /// Layer `o * (n + 3) + i` is octave `o`'s layer `i`. Octave `o + 1`'s
    /// layer 0 is octave `o`'s layer `n` decimated, which is why the octave's
    /// scale schedule continues without a seam.
    fn build_pyramid(&self, vol: &Image3D) -> Vec<Layer> {
        let n = self.config.n_octave_layers.max(1);
        let (dx, dy, dz) = vol.dims();
        let dim_min = dx.min(dy).min(dz);
        let min_dim = self.config.min_dimension.max(1);
        let n_octave = if dim_min > min_dim {
            ((dim_min as f32 / min_dim as f32).log2().floor() as usize) + 1
        } else {
            1
        }
        .max(1);

        let per_octave = n + 3;
        let kappa = 2.0f32.powf(1.0 / n as f32);
        let base_scale = self.config.sigma_base / kappa;
        // The first layer's blur is whatever is needed to take the input's
        // assumed blur up to `base_scale`.
        let first_sigma = (base_scale * base_scale
            - self.config.sigma_source * self.config.sigma_source)
            .max(0.0)
            .sqrt();

        let mut pyramid: Vec<Layer> = Vec::with_capacity(n_octave * per_octave);
        let mut dim = [dx, dy, dz];
        let mut unit = self.physical_unit;

        for o in 0..n_octave {
            // Layer 0 of octave `o` carries the same *physical* blur as layer
            // `n` of octave `o - 1`: decimating halves the sampling without
            // changing the blur, so the scale number doubles. Every scale here
            // is in absolute physical units, which is what the `unit`-scaled
            // coordinates in the orientation and descriptor stages expect --
            // resetting it to `base_scale` each octave would halve every window
            // above octave 0.
            let mut scale = base_scale * kappa.powi(n as i32 * o as i32);
            let mut prev_scale = scale;
            for i in 0..per_octave {
                let sigma = if i == 0 {
                    if o == 0 {
                        first_sigma
                    } else {
                        // A pure decimation: the blur is already there.
                        0.0
                    }
                } else {
                    // The increment that takes `prev_scale` to `scale`.
                    (kappa * kappa - 1.0).sqrt() * prev_scale
                };

                let data = if i == 0 {
                    if o == 0 {
                        let ks = gaussian::anisotropic_3d_kernels(sigma, unit);
                        let mut dst = vec![0.0f32; dim[0] * dim[1] * dim[2]];
                        let mut scratch = vec![0.0f32; dim[0] * dim[1] * dim[2]];
                        gaussian::blur_3d(
                            vol.as_slice(),
                            dim[0],
                            dim[1],
                            dim[2],
                            &ks[0],
                            &ks[1],
                            &ks[2],
                            &mut scratch,
                            &mut dst,
                        );
                        dst
                    } else {
                        let prev = &pyramid[(o - 1) * per_octave + n];
                        let mut dst = vec![0.0f32; dim[0] * dim[1] * dim[2]];
                        gaussian::downsample_3d(
                            &prev.data,
                            prev.dim[0],
                            prev.dim[1],
                            &mut dst,
                            dim[0],
                            dim[1],
                            dim[2],
                        );
                        dst
                    }
                } else {
                    let prev = &pyramid[o * per_octave + i - 1];
                    let ks = gaussian::anisotropic_3d_kernels(sigma, unit);
                    let mut dst = vec![0.0f32; dim[0] * dim[1] * dim[2]];
                    let mut scratch = vec![0.0f32; dim[0] * dim[1] * dim[2]];
                    gaussian::blur_3d(
                        &prev.data,
                        dim[0],
                        dim[1],
                        dim[2],
                        &ks[0],
                        &ks[1],
                        &ks[2],
                        &mut scratch,
                        &mut dst,
                    );
                    dst
                };

                pyramid.push(Layer {
                    data,
                    dim,
                    unit,
                    octave: o,
                    scale,
                    max_abs: -1.0,
                });
                prev_scale = scale;
                scale *= kappa;
            }
            // The next octave samples half as often, so its voxels are twice
            // as large physically. This is the whole reason the anisotropic
            // kernel exists.
            dim = [dim[0] / 2, dim[1] / 2, dim[2] / 2];
            unit = [unit[0] * 2.0, unit[1] * 2.0, unit[2] * 2.0];
        }
        pyramid
    }

    // -----------------------------------------------------------------------
    // Extrema
    // -----------------------------------------------------------------------

    /// 26-neighbour DoG extrema, gated on the layer's contrast.
    fn detect_extrema(&self, dog: &[Layer]) -> Vec<Keypoint3D> {
        let n = self.config.n_octave_layers.max(1);
        let per_octave = n + 2;
        let octaves = dog.len() / per_octave;
        let alpha = self.config.alpha;
        let neighbourhood = self.config.extremum_neighbourhood;

        let per_octave_kp: Vec<Vec<Keypoint3D>> = (0..octaves)
            .into_par_iter()
            .map(|m| {
                let mut found = Vec::new();
                // The first and last DoG layer of an octave have no neighbour
                // on one side, so only layers 1..=n can hold an extremum.
                for i in 1..=n {
                    let li = m * per_octave + i;
                    let (prev, cur, next) = (&dog[li - 1], &dog[li], &dog[li + 1]);
                    let (w, h, d) = (cur.dim[0], cur.dim[1], cur.dim[2]);
                    let cutoff = alpha * cur.max_abs;
                    for z in IMG_BORDER..d as i64 - IMG_BORDER {
                        for y in IMG_BORDER..h as i64 - IMG_BORDER {
                            for x in IMG_BORDER..w as i64 - IMG_BORDER {
                                let (xi, yi, zi) = (x as usize, y as usize, z as usize);
                                let idx = zi * h * w + yi * w + xi;
                                let v = cur.data[idx];
                                if v.abs() < cutoff {
                                    continue;
                                }
                                if !is_extremum([prev, cur, next], 1, w, h, idx, v, neighbourhood) {
                                    continue;
                                }
                                found.push(Keypoint3D {
                                    coor_layer: Point3D::new(x as f32, y as f32, z as f32),
                                    coor_img: Point3D::new(0.0, 0.0, 0.0),
                                    octave: m,
                                    layer: i,
                                    scale: cur.scale,
                                    rotation: [[0.0; 3]; 3],
                                });
                            }
                        }
                    }
                }
                found
            })
            .collect();
        per_octave_kp.into_iter().flatten().collect()
    }

    /// Keep the candidates whose structure tensor is well conditioned and whose
    /// gradient is aligned with a principal direction; build their frames.
    fn assign_orientation(
        &self,
        candidates: Vec<Keypoint3D>,
        pyramid: &[Layer],
    ) -> Vec<Keypoint3D> {
        let n = self.config.n_octave_layers.max(1);
        let cfg = self.config;
        let accepted: Vec<Option<Keypoint3D>> = candidates
            .into_par_iter()
            .map(|kp| {
                let g = &pyramid[kp.layer + kp.octave * (n + 3)];
                let unit = g.unit;
                let sigma_w = 1.5 * kp.scale;
                let radius = 3.0 * sigma_w;
                let c = [kp.coor_layer.x, kp.coor_layer.y, kp.coor_layer.z];

                // The window is a sphere, so its bounding box on each axis is
                // `radius / unit` -- the finer the sampling, the more voxels.
                let bounds = |axis: usize| -> (i64, i64) {
                    let r = radius / unit[axis];
                    let lo = ((c[axis] - r).floor() as i64).max(IMG_BORDER);
                    let hi = ((c[axis] + r).ceil() as i64).min(g.dim[axis] as i64 - IMG_BORDER);
                    (lo, hi)
                };
                let (x0, x1) = bounds(0);
                let (y0, y1) = bounds(1);
                let (z0, z1) = bounds(2);

                let mut st = [0.0f32; 6]; // xx, xy, xz, yy, yz, zz
                let mut dv = [0.0f32; 3];
                let sigma_w2 = 2.0 * sigma_w * sigma_w;
                for z in z0..z1 {
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let phys = [
                                (x as f32 - c[0]) * unit[0],
                                (y as f32 - c[1]) * unit[1],
                                (z as f32 - c[2]) * unit[2],
                            ];
                            let dist = norm3(phys);
                            if dist > radius {
                                continue;
                            }
                            let weight = (-(dist * dist) / sigma_w2).exp();
                            let grad = gradient_at(g, x as usize, y as usize, z as usize);
                            st[0] += grad[0] * grad[0] * weight;
                            st[1] += grad[0] * grad[1] * weight;
                            st[2] += grad[0] * grad[2] * weight;
                            st[3] += grad[1] * grad[1] * weight;
                            st[4] += grad[1] * grad[2] * weight;
                            st[5] += grad[2] * grad[2] * weight;
                            dv[0] += grad[0] * weight;
                            dv[1] += grad[1] * weight;
                            dv[2] += grad[2] * weight;
                        }
                    }
                }

                // A keypoint with no net gradient has no meaningful direction.
                if norm3(dv).powi(2) < cfg.gradient_threshold {
                    return None;
                }
                let (vals, vecs) = symmetric_eigen_3x3(st);
                // Descending eigenvalue order. Sorting an index array rather
                // than zipping values with vectors keeps each eigenvector
                // attached to its own eigenvalue, which is the thing that is
                // easy to get wrong.
                let mut order = [0usize, 1, 2];
                order.sort_by(|&x, &y| vals[y].partial_cmp(&vals[x]).unwrap());
                let vals = [vals[order[0]], vals[order[1]], vals[order[2]]];
                let mut vecs = [vecs[order[0]], vecs[order[1]], vecs[order[2]]];
                // Two comparable eigenvalues mean the direction is ambiguous.
                if vals[1] / vals[0] > cfg.beta
                    || vals[2] / vals[1] > cfg.beta
                    || (vals[0] - vals[1]).abs() < f32::EPSILON
                    || (vals[1] - vals[2]).abs() < f32::EPSILON
                    || (vals[2] - vals[0]).abs() < f32::EPSILON
                {
                    return None;
                }

                let dvn = norm3(dv);
                let mut cos_phi = f32::MAX;
                // Only the two principal directions. The third is the normal, and
                // the frame's third axis is their cross product rather than that
                // eigenvector -- so sign-fixing it would be dead work, and
                // including it in `cos_phi` would only ever lower the minimum and
                // reject keypoints the reference keeps. (Measured: all three
                // drops a 64^3 speckle volume from 31 keypoints to 3.)
                for q in vecs[..2].iter_mut() {
                    let qd = dot3(*q, dv);
                    let abs_cos = (qd / (norm3(*q) * dvn)).abs();
                    cos_phi = cos_phi.min(abs_cos);
                    // Fix the sign so the frame is deterministic: the paper's
                    // eigenvector sign is arbitrary, and without this two
                    // views of the same feature can get opposite frames.
                    let sgn = if qd > 0.0 { 1.0 } else { -1.0 };
                    *q = [q[0] * sgn, q[1] * sgn, q[2] * sgn];
                }
                // `gamma` is a cosine, so a *smaller* value means the gradient
                // is further from both principal directions.
                if cos_phi < cfg.gamma {
                    return None;
                }

                let r0 = vecs[0];
                let r1 = vecs[1];
                let r2 = cross3(r0, r1);
                let f = 2f32.powi(kp.octave as i32);
                Some(Keypoint3D {
                    coor_layer: kp.coor_layer,
                    coor_img: Point3D::new(
                        kp.coor_layer.x * f,
                        kp.coor_layer.y * f,
                        kp.coor_layer.z * f,
                    ),
                    octave: kp.octave,
                    layer: kp.layer,
                    scale: kp.scale,
                    rotation: [r0, r1, r2],
                })
            })
            .collect();
        accepted.into_iter().flatten().collect()
    }

    // -----------------------------------------------------------------------
    // Descriptor
    // -----------------------------------------------------------------------

    fn construct_descriptors(
        &self,
        keypoints: &[Keypoint3D],
        pyramid: &[Layer],
    ) -> Vec<[f32; DESC3D_LEN]> {
        let n = self.config.n_octave_layers.max(1);
        let truncate = self.config.truncate_threshold;
        keypoints
            .par_iter()
            .map(|kp| {
                let g = &pyramid[kp.layer + kp.octave * (n + 3)];
                let unit = g.unit;
                let sigma = 5.0 * std::f32::consts::SQRT_2 * kp.scale;
                let sphere = 2.0 * sigma;
                // The subregion is the cube inscribed in that sphere.
                let cube = sphere / std::f32::consts::SQRT_2;
                let c = [kp.coor_layer.x, kp.coor_layer.y, kp.coor_layer.z];
                let mut desc = [0.0f32; DESC3D_LEN];

                let bounds = |axis: usize| -> (i64, i64) {
                    let r = sphere / unit[axis];
                    let lo = ((c[axis] - r).floor() as i64).max(IMG_BORDER);
                    let hi = ((c[axis] + r).ceil() as i64).min(g.dim[axis] as i64 - IMG_BORDER);
                    (lo, hi)
                };
                let (x0, x1) = bounds(0);
                let (y0, y1) = bounds(1);
                let (z0, z1) = bounds(2);
                let sigma2 = sigma * sigma;

                for z in z0..z1 {
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let phys = [
                                (x as f32 - c[0]) * unit[0],
                                (y as f32 - c[1]) * unit[1],
                                (z as f32 - c[2]) * unit[2],
                            ];
                            let dist = norm3(phys);
                            if dist > sphere {
                                continue;
                            }
                            let rot = kp.rotate(phys);
                            // Map the cube onto [0, 4] per axis, keypoint at 1.5.
                            let sub = [
                                2.0 * (rot[0] + cube) / cube - 0.5,
                                2.0 * (rot[1] + cube) / cube - 0.5,
                                2.0 * (rot[2] + cube) / cube - 0.5,
                            ];
                            // The sphere's shell outside its inscribed cube is
                            // not part of the descriptor.
                            if sub.iter().any(|&v| v <= -0.5 || v >= 3.5) {
                                continue;
                            }

                            let weight = (-0.5 * (dist * dist) / sigma2).exp();
                            let grad = gradient_at(g, x as usize, y as usize, z as usize);
                            // The Gaussian weight is applied to the gradient
                            // *before* the rotation, so that a sample's
                            // influence falls off with distance from the
                            // keypoint in every direction.
                            let grad =
                                kp.rotate([grad[0] * weight, grad[1] * weight, grad[2] * weight]);
                            let mag = norm3(grad);
                            if mag * mag < f32::EPSILON * 10.0 {
                                continue;
                            }

                            let Some((tri, bary)) = locate_triangle(grad) else {
                                continue;
                            };

                            // Trilinear scatter. `floor`, not a cast: a quarter
                            // of these coordinates are negative and the two
                            // differ there.
                            let base = [sub[0].floor(), sub[1].floor(), sub[2].floor()];
                            let frac = [sub[0] - base[0], sub[1] - base[1], sub[2] - base[2]];
                            for dz in 0..2 {
                                for dy in 0..2 {
                                    for dx in 0..2 {
                                        let lx = base[0] as i64 + dx;
                                        let ly = base[1] as i64 + dy;
                                        let lz = base[2] as i64 + dz;
                                        let cells = DESC3D_CELLS as i64;
                                        if lx < 0
                                            || ly < 0
                                            || lz < 0
                                            || lx >= cells
                                            || ly >= cells
                                            || lz >= cells
                                        {
                                            continue;
                                        }
                                        let w = if dx == 0 { 1.0 - frac[0] } else { frac[0] }
                                            * if dy == 0 { 1.0 - frac[1] } else { frac[1] }
                                            * if dz == 0 { 1.0 - frac[2] } else { frac[2] };
                                        let cube_idx =
                                            (lx + ly * cells + lz * cells * cells) as usize;
                                        for v in 0..3 {
                                            let bin = ICO_TRIANGLE[tri][v];
                                            desc[cube_idx * DESC3D_BINS + bin] += mag * w * bary[v];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Normalise, clamp, renormalise -- the same illumination
                // invariance argument as the 2D descriptor.
                normalise(&mut desc);
                for v in desc.iter_mut() {
                    if *v > truncate {
                        *v = truncate;
                    }
                }
                normalise(&mut desc);
                desc
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Pyramid helpers
// ---------------------------------------------------------------------------

/// `dog[o][i] = gaussian[o][i + 1] - gaussian[o][i]`.
fn build_dog_pyramid(gaussian_pyramid: &[Layer], n_layers: usize) -> Vec<Layer> {
    let per_octave = n_layers + 3;
    let octaves = gaussian_pyramid.len() / per_octave;
    let dog_per_octave = n_layers + 2;

    let per_octave_dog: Vec<Vec<Layer>> = (0..octaves)
        .into_par_iter()
        .map(|m| {
            (0..dog_per_octave)
                .map(|i| {
                    let a = &gaussian_pyramid[m * per_octave + i + 1];
                    let b = &gaussian_pyramid[m * per_octave + i];
                    let data: Vec<f32> = a.data.iter().zip(&b.data).map(|(x, y)| x - y).collect();
                    let max_abs = data.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    Layer {
                        data,
                        dim: a.dim,
                        unit: a.unit,
                        octave: a.octave,
                        scale: a.scale,
                        max_abs,
                    }
                })
                .collect()
        })
        .collect();
    per_octave_dog.into_iter().flatten().collect()
}

/// Which neighbours a DoG sample has to beat to count as an extremum.
///
/// The two differ by far more than a constant factor, which is why this is
/// worth exposing. Neither looks at a *diagonal* neighbour, so any voxel on a
/// monotone ridge running diagonally beats all eight of its face and
/// cross-layer neighbours and is accepted. On a noisy field that is several
/// voxels per real feature.
///
/// Measured on the original implementation's own Torus volumes, over a 320 x 300 x 320 crop:
///
/// | | [`Eight`](Self::Eight) | [`TwentySix`](Self::TwentySix) |
/// |---|---|---|
/// | keypoints | 15395 | 3338 |
/// | with another keypoint within 2 voxels | 23.8% | 4.4% |
/// | matches after the ratio test | 4527 | 986 |
/// | of the original implementation's reference pairs reproduced | 64.9% | 16.1% |
/// | detection time | 24.8 s | 7.8 s |
///
/// Both produce *correct* matches -- the reproduced pairs land on the same
/// target voxel to a median of 0.000 either way, and the displacement
/// distribution matches the reference's to within a voxel on every axis. The
/// choice is therefore recall against redundancy and time: `Eight` yields 4.6x
/// more correspondences for a downstream feature-affine stage to seed from, at
/// 3x the cost and with a quarter of them near-duplicates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtremumNeighbourhood {
    /// The six face neighbours, plus the sample at the same position in the
    /// two adjacent DoG layers. This is what the original implementation's `detectExtrema`
    /// compares, and it is what its reference keypoint tables were produced
    /// with.
    Eight,
    /// All 26 neighbours across the three layers. This is what Rister et al.
    /// specify, and the default.
    TwentySix,
}

/// The offsets probed in the layer under test and in the layers either side of
/// it.
///
/// The centre layer never probes `(0, 0, 0)`, so a sample is not compared
/// against itself; the neighbouring layers always do, because the sample at the
/// *same* position in the layer either side is what makes the test a
/// scale-space test rather than a per-layer one.
fn extremum_offsets(
    neighbourhood: ExtremumNeighbourhood,
    centre_layer: bool,
) -> &'static [(i64, i64, i64)] {
    const FACE_6: [(i64, i64, i64); 6] = [
        (0, 0, -1),
        (0, 0, 1),
        (0, -1, 0),
        (0, 1, 0),
        (-1, 0, 0),
        (1, 0, 0),
    ];
    const ORIGIN: [(i64, i64, i64); 1] = [(0, 0, 0)];
    const ALL_26: [(i64, i64, i64); 26] = [
        (-1, -1, -1),
        (-1, -1, 0),
        (-1, -1, 1),
        (-1, 0, -1),
        (-1, 0, 0),
        (-1, 0, 1),
        (-1, 1, -1),
        (-1, 1, 0),
        (-1, 1, 1),
        (0, -1, -1),
        (0, -1, 0),
        (0, -1, 1),
        (0, 0, -1),
        (0, 0, 1),
        (0, 1, -1),
        (0, 1, 0),
        (0, 1, 1),
        (1, -1, -1),
        (1, -1, 0),
        (1, -1, 1),
        (1, 0, -1),
        (1, 0, 0),
        (1, 0, 1),
        (1, 1, -1),
        (1, 1, 0),
        (1, 1, 1),
    ];
    const ALL_27: [(i64, i64, i64); 27] = [
        (-1, -1, -1),
        (-1, -1, 0),
        (-1, -1, 1),
        (-1, 0, -1),
        (-1, 0, 0),
        (-1, 0, 1),
        (-1, 1, -1),
        (-1, 1, 0),
        (-1, 1, 1),
        (0, -1, -1),
        (0, -1, 0),
        (0, -1, 1),
        (0, 0, -1),
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, -1),
        (0, 1, 0),
        (0, 1, 1),
        (1, -1, -1),
        (1, -1, 0),
        (1, -1, 1),
        (1, 0, -1),
        (1, 0, 0),
        (1, 0, 1),
        (1, 1, -1),
        (1, 1, 0),
        (1, 1, 1),
    ];
    match (neighbourhood, centre_layer) {
        (ExtremumNeighbourhood::Eight, true) => &FACE_6,
        (ExtremumNeighbourhood::Eight, false) => &ORIGIN,
        (ExtremumNeighbourhood::TwentySix, true) => &ALL_26,
        (ExtremumNeighbourhood::TwentySix, false) => &ALL_27,
    }
}

/// Strictly greater than every neighbour probed, or strictly less than all of
/// them.
fn is_extremum(
    layers: [&Layer; 3],
    center: usize,
    w: usize,
    h: usize,
    idx: usize,
    v: f32,
    neighbourhood: ExtremumNeighbourhood,
) -> bool {
    let mut greater = true;
    let mut less = true;
    for (li, layer) in layers.iter().enumerate() {
        for &(dx, dy, dz) in extremum_offsets(neighbourhood, li == center) {
            let o = (idx as i64 + dz * (w * h) as i64 + dy * w as i64 + dx) as usize;
            let n = layer.data[o];
            if n >= v {
                greater = false;
            }
            if n <= v {
                less = false;
            }
        }
    }
    greater || less
}

// ---------------------------------------------------------------------------
// Small vector helpers
// ---------------------------------------------------------------------------

fn norm3(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Central-difference gradient at a voxel, divided by the physical voxel size
/// so the result is a derivative with respect to physical distance.
fn gradient_at(layer: &Layer, x: usize, y: usize, z: usize) -> [f32; 3] {
    let (w, h) = (layer.dim[0], layer.dim[1]);
    let i = z * h * w + y * w + x;
    [
        0.5 * (layer.data[i + 1] - layer.data[i - 1]) / layer.unit[0],
        0.5 * (layer.data[i + w] - layer.data[i - w]) / layer.unit[1],
        0.5 * (layer.data[i + w * h] - layer.data[i - w * h]) / layer.unit[2],
    ]
}

fn normalise(d: &mut [f32; DESC3D_LEN]) {
    let n = d.iter().map(|v| v * v).sum::<f32>().sqrt();
    if n > 0.0 {
        let inv = 1.0 / n;
        for v in d.iter_mut() {
            *v *= inv;
        }
    }
}

// ---------------------------------------------------------------------------
// Structure tensor eigendecomposition
// ---------------------------------------------------------------------------

/// Eigen-decomposition of a symmetric 3x3 given as `[xx, xy, xz, yy, yz, zz]`.
///
/// Cyclic Jacobi: a symmetric matrix is diagonalised by a sequence of plane
/// rotations, and for a 3x3 the classic sweeps converge in a handful of
/// iterations. Written out rather than pulled in because this is the only place
/// in the workspace that needs an eigensolver, and a dependency for forty lines
/// of arithmetic would be a poor trade.
///
/// Returns the eigenvalues and unit eigenvectors, unsorted.
// The rotations below are index algebra on a 3x3: the whole point is to combine
// rows and columns `p` and `q`, which an iterator cannot express more clearly.
#[allow(clippy::needless_range_loop)]
fn symmetric_eigen_3x3(st: [f32; 6]) -> ([f32; 3], [[f32; 3]; 3]) {
    let mut a = [
        [st[0], st[1], st[2]],
        [st[1], st[3], st[4]],
        [st[2], st[4], st[5]],
    ];
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for _ in 0..32 {
        // Largest off-diagonal magnitude decides the next rotation.
        let (mut p, mut q, mut best) = (0usize, 1usize, 0.0f32);
        for i in 0..3 {
            for j in (i + 1)..3 {
                if a[i][j].abs() > best {
                    best = a[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if best < 1e-12 {
            break;
        }
        // The angle that zeroes a[p][q].
        let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
        let c = 1.0 / (t * t + 1.0).sqrt();
        let s = t * c;
        for k in 0..3 {
            let akp = a[k][p];
            let akq = a[k][q];
            a[k][p] = c * akp - s * akq;
            a[k][q] = s * akp + c * akq;
        }
        for k in 0..3 {
            let apk = a[p][k];
            let aqk = a[q][k];
            a[p][k] = c * apk - s * aqk;
            a[q][k] = s * apk + c * aqk;
        }
        for k in 0..3 {
            let vkp = v[k][p];
            let vkq = v[k][q];
            v[k][p] = c * vkp - s * vkq;
            v[k][q] = s * vkp + c * vkq;
        }
    }

    let vals = [a[0][0], a[1][1], a[2][2]];
    // Columns of `v` are the eigenvectors; store them as rows.
    let vecs = [
        normalise3([v[0][0], v[1][0], v[2][0]]),
        normalise3([v[0][1], v[1][1], v[2][1]]),
        normalise3([v[0][2], v[1][2], v[2][2]]),
    ];
    (vals, vecs)
}

fn normalise3(v: [f32; 3]) -> [f32; 3] {
    let n = norm3(v);
    if n > 0.0 {
        [v[0] / n, v[1] / n, v[2] / n]
    } else {
        v
    }
}

// ---------------------------------------------------------------------------
// Icosahedron intersection
// ---------------------------------------------------------------------------

/// Which of the 20 icosahedron faces the ray `dir` passes through, and where.
///
/// Returns `(face_index, barycentric)` with the barycentric coordinates summing
/// to 1, or `None` if no face contains the ray -- which cannot happen for a
/// unit vector on a closed icosahedron, but is checked rather than assumed
/// because a degenerate direction would otherwise index the wrong bins.
fn locate_triangle(dir: [f32; 3]) -> Option<(usize, [f32; 3])> {
    for (i, tri) in ICO_TRIANGLE.iter().enumerate() {
        let v0 = ICO_VERTEX[tri[0]];
        let v1 = ICO_VERTEX[tri[1]];
        let v2 = ICO_VERTEX[tri[2]];
        let e1 = sub3(v1, v0);
        let e2 = sub3(v2, v0);
        let t = [-v0[0], -v0[1], -v0[2]];

        let p = cross3(dir, e2);
        let det = dot3(e1, p);
        if det.abs() < f32::EPSILON * 10.0 {
            continue;
        }
        let inv = 1.0 / det;
        let q = cross3(t, e1);
        let bz = inv * dot3(dir, q);
        let by = inv * dot3(p, t);
        let bx = 1.0 - by - bz;
        let k = inv * dot3(q, e2);
        if k < 0.0 {
            continue;
        }
        if bx < -f32::EPSILON * 10.0 || by < -f32::EPSILON * 10.0 || bz < -f32::EPSILON * 10.0 {
            continue;
        }
        // Barycentric coordinates must reconstruct the ray.
        let r = [
            k * dir[0] - bx * v0[0] - by * v1[0] - bz * v2[0],
            k * dir[1] - bx * v0[1] - by * v1[1] - bz * v2[1],
            k * dir[2] - bx * v0[2] - by * v1[2] - bz * v2[2],
        ];
        if norm3(r) > f32::EPSILON * 10.0 {
            continue;
        }
        return Some((i, [bx, by, bz]));
    }
    None
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

// ---------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------

/// Ratio matching with many-to-one correspondences removed.
///
/// The first pass is the usual nearest/second-nearest test. It is not enough on
/// its own: several reference features can independently pick the same target
/// feature as their nearest, and only one of them can be right. Those groups
/// are found by sorting on the target index and re-applying the ratio test
/// *within* the group, which keeps a pair only when its winner is clearly
/// better than the runner-up among its rivals.
pub fn monodirectional_match(
    ref_desc: &[[f32; DESC3D_LEN]],
    tar_desc: &[[f32; DESC3D_LEN]],
    ratio: f32,
) -> Vec<(usize, usize)> {
    if ref_desc.is_empty() || tar_desc.is_empty() {
        return Vec::new();
    }
    let ratio2 = ratio * ratio;

    // Pass 1: nearest and second nearest per reference descriptor.
    let mut pairs: Vec<(usize, usize, f32)> = ref_desc
        .par_iter()
        .enumerate()
        .filter_map(|(i, a)| {
            let (mut d0, mut d1) = (f32::INFINITY, f32::INFINITY);
            let mut j0 = 0usize;
            for (j, b) in tar_desc.iter().enumerate() {
                let d = sq_distance(a, b);
                if d < d0 {
                    d1 = d0;
                    d0 = d;
                    j0 = j;
                } else if d < d1 {
                    d1 = d;
                }
            }
            (d0 < ratio2 * d1).then_some((i, j0, d0))
        })
        .collect();
    if pairs.len() < 2 {
        return pairs.into_iter().map(|(i, j, _)| (i, j)).collect();
    }

    // Pass 2: group by target index.
    pairs.sort_unstable_by_key(|p| p.1);
    let mut keep = vec![true; pairs.len()];
    let mut start = 0usize;
    while start < pairs.len() {
        let mut end = start + 1;
        while end < pairs.len() && pairs[end].1 == pairs[start].1 {
            end += 1;
        }
        if end - start > 1 {
            // Keep the group's winner only if it also clears the ratio test
            // against the group's runner-up.
            let mut order: Vec<usize> = (start..end).collect();
            order.sort_by(|&a, &b| pairs[a].2.partial_cmp(&pairs[b].2).unwrap());
            let best = pairs[order[0]].2;
            let second = pairs[order[1]].2;
            for &k in &order {
                keep[k] = false;
            }
            if best < ratio2 * second {
                keep[order[0]] = true;
            }
        }
        start = end;
    }

    let mut out: Vec<(usize, usize)> = pairs
        .iter()
        .zip(&keep)
        .filter(|(_, &k)| k)
        .map(|(p, _)| (p.0, p.1))
        .collect();
    // Restore reference order, which is what a caller expects.
    out.sort_unstable_by_key(|p| p.0);
    out
}

fn sq_distance(a: &[f32; DESC3D_LEN], b: &[f32; DESC3D_LEN]) -> f32 {
    let mut d = 0.0f32;
    for k in 0..DESC3D_LEN {
        let t = a[k] - b[k];
        d += t * t;
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic speckle volume.
    ///
    /// Built as a sum of random plane waves with wavelengths of 5 to 15 voxels,
    /// which is band-limited by construction. The obvious alternative --
    /// blurring white noise and stretching the result to full range -- is a
    /// trap: the stretch amplifies whatever high-frequency residue the blur
    /// left behind, so the field ends up dominated by content at the very
    /// finest scale. That version produced four scale-space extrema in a 40^3
    /// volume and looked like a broken detector.
    fn speckle(d: usize, h: usize, w: usize, seed: u32) -> Image3D {
        let mut state = seed | 1;
        let mut rand = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / 16_777_216.0
        };
        let mut field = vec![0.0f32; d * h * w];
        for _ in 0..96 {
            let mut u = [rand() - 0.5, rand() - 0.5, rand() - 0.5];
            let m = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt().max(1e-6);
            for c in u.iter_mut() {
                *c /= m;
            }
            // A wide band of wavelengths, so the field has structure at every
            // octave rather than only the finest one.
            let lambda = 4.0 + rand() * 36.0;
            let k = std::f32::consts::TAU / lambda;
            let phi = rand() * std::f32::consts::TAU;
            for z in 0..d {
                for y in 0..h {
                    for x in 0..w {
                        let p = k * (u[0] * x as f32 + u[1] * y as f32 + u[2] * z as f32) + phi;
                        field[z * h * w + y * w + x] += p.cos();
                    }
                }
            }
        }
        let (lo, hi) = field
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        let span = (hi - lo).max(1e-6);
        for v in field.iter_mut() {
            *v = (*v - lo) / span * 255.0;
        }
        Image3D::from_vec(w, h, d, field).unwrap()
    }

    /// Every unit direction must land in exactly one of the 20 faces. A wrong
    /// vertex table would still return *a* face for most directions, so this
    /// checks coverage over the whole sphere rather than a few spot values --
    /// and it is the one test that would catch a transposed triangle list,
    /// which would otherwise scramble every descriptor silently.
    #[test]
    fn the_icosahedron_covers_every_direction_exactly_once() {
        let mut hits = [0usize; 20];
        let mut misses = 0usize;
        let mut multi = 0usize;
        // A Fibonacci sphere: near-uniform and deterministic.
        let n = 20_000;
        let golden = (1.0 + 5.0f64.sqrt()) / 2.0;
        for i in 0..n {
            let theta = std::f64::consts::TAU * i as f64 / golden;
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let r = (1.0 - z * z).sqrt();
            let dir = [r * theta.cos(), r * theta.sin(), z].map(|v| v as f32);
            let mut found = Vec::new();
            for t in 0..ICO_TRIANGLE.len() {
                if locate_triangle(dir).map(|(i, _)| i) == Some(t) {
                    found.push(t);
                }
            }
            match found.len() {
                0 => misses += 1,
                1 => hits[found[0]] += 1,
                _ => multi += 1,
            }
        }
        assert_eq!(misses, 0, "{misses} directions hit no face");
        assert_eq!(multi, 0, "{multi} directions hit more than one face");
        for (i, &h) in hits.iter().enumerate() {
            assert!(h > 0, "face {i} was never hit");
        }
    }

    /// The barycentric coordinates must sum to one and be non-negative.
    #[test]
    fn barycentric_coordinates_are_a_partition_of_unity() {
        for tri in ICO_TRIANGLE.iter() {
            let v0 = ICO_VERTEX[tri[0]];
            let v1 = ICO_VERTEX[tri[1]];
            let v2 = ICO_VERTEX[tri[2]];
            let centroid = [
                (v0[0] + v1[0] + v2[0]) / 3.0,
                (v0[1] + v1[1] + v2[1]) / 3.0,
                (v0[2] + v1[2] + v2[2]) / 3.0,
            ];
            let (_, b) = locate_triangle(centroid).expect("the centroid must hit a face");
            assert!((b[0] + b[1] + b[2] - 1.0).abs() < 1e-4, "sum {:?}", b);
            assert!(b.iter().all(|&x| x >= -1e-6), "negative barycentric {b:?}");
        }
    }

    /// Jacobi must reproduce the known spectrum of a matrix whose eigenvalues
    /// are obvious by construction.
    #[test]
    fn the_eigendecomposition_is_correct() {
        // diag(3, 2, 1) rotated by 30 degrees about z.
        let (c, s) = (30f32.to_radians().cos(), 30f32.to_radians().sin());
        // A = R diag R^T, with R the rotation about z.
        let st = [
            c * c * 3.0 + s * s * 2.0, // xx
            c * s * 3.0 - s * c * 2.0, // xy
            0.0,                       // xz
            s * s * 3.0 + c * c * 2.0, // yy
            0.0,                       // yz
            1.0,                       // zz
        ];
        let (mut vals, vecs) = symmetric_eigen_3x3(st);
        vals.sort_by(|a, b| b.partial_cmp(a).unwrap());
        for (got, want) in vals.iter().zip([3.0, 2.0, 1.0]) {
            assert!((got - want).abs() < 1e-4, "eigenvalues {vals:?}");
        }
        // Every returned vector must be a unit eigenvector.
        for (i, v) in vecs.iter().enumerate() {
            assert!((norm3(*v) - 1.0).abs() < 1e-5);
            let av = [
                st[0] * v[0] + st[1] * v[1] + st[2] * v[2],
                st[1] * v[0] + st[3] * v[1] + st[4] * v[2],
                st[2] * v[0] + st[4] * v[1] + st[5] * v[2],
            ];
            // A v must be parallel to v; its cross product with v vanishes.
            let x = cross3(av, *v);
            assert!(norm3(x) < 1e-3, "vector {i} is not an eigenvector: {x:?}");
        }
    }

    #[test]
    fn a_constant_volume_yields_nothing() {
        let vol = Image3D::from_vec(24, 24, 24, vec![7.0f32; 24 * 24 * 24]).unwrap();
        let f = Sift3D::new().detect(&vol);
        assert!(
            f.is_empty(),
            "a constant volume produced {} keypoints",
            f.len()
        );
    }

    #[test]
    fn keypoints_land_inside_the_volume() {
        let (d, h, w) = (64usize, 64, 64);
        let vol = speckle(d, h, w, 11);
        let f = Sift3D::new().detect(&vol);
        assert!(f.len() > 10, "only {} keypoints", f.len());
        for kp in &f.keypoints {
            assert!(
                kp.coor_img.x >= 0.0 && kp.coor_img.x < w as f32,
                "x {}",
                kp.coor_img.x
            );
            assert!(
                kp.coor_img.y >= 0.0 && kp.coor_img.y < h as f32,
                "y {}",
                kp.coor_img.y
            );
            assert!(
                kp.coor_img.z >= 0.0 && kp.coor_img.z < d as f32,
                "z {}",
                kp.coor_img.z
            );
            assert!(kp.scale > 0.0);
            // The frame must be orthonormal, or the descriptor is a shear.
            let r = kp.rotation;
            for (i, row) in r.iter().enumerate() {
                assert!((norm3(*row) - 1.0).abs() < 1e-4, "row {i} is not unit");
            }
            assert!(
                dot3(r[0], r[1]).abs() < 1e-4,
                "rows 0 and 1 are not orthogonal"
            );
            assert!(
                dot3(r[0], r[2]).abs() < 1e-4,
                "rows 0 and 2 are not orthogonal"
            );
        }
    }

    #[test]
    fn a_descriptor_is_unit_norm() {
        let vol = speckle(64, 64, 64, 23);
        let f = Sift3D::new().detect(&vol);
        assert!(!f.is_empty(), "no keypoints in a speckle volume");
        assert_eq!(f.descriptors.len(), f.keypoints.len());
        for d in &f.descriptors {
            let n: f32 = d.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((n - 1.0).abs() < 1e-4, "descriptor norm {n}");
            assert!(d.iter().all(|&v| v >= 0.0), "a component went negative");
            let peak = d.iter().cloned().fold(0.0f32, f32::max);
            assert!(peak >= f32::MIN_POSITIVE, "an all-zero descriptor survived");
        }
    }

    #[test]
    fn an_identical_volume_matches_itself() {
        let vol = speckle(64, 64, 64, 31);
        let s = Sift3D::new();
        let m = s.compute(&vol, &vol);
        assert!(!m.is_empty(), "a volume did not match itself");
        assert_eq!(m.ref_points.len(), m.tar_points.len());
        for (a, b) in m.ref_points.iter().zip(&m.tar_points) {
            let d = ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt();
            assert!(d < 1e-3, "a self-match moved by {d}");
        }
    }

    #[test]
    fn a_pure_translation_moves_keypoints_by_the_shift() {
        let (d, h, w) = (64usize, 64, 64);
        let base = speckle(d, h, w, 41);
        // Shift the volume by (+2, +1, 0) voxels, zero-filling the vacated
        // region so the two volumes still share most of their content.
        let (sx, sy) = (2usize, 1usize);
        let mut shifted = vec![0.0f32; d * h * w];
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    if x + sx < w && y + sy < h {
                        shifted[z * h * w + (y + sy) * w + x + sx] = base.at(z, y, x);
                    }
                }
            }
        }
        let tar = Image3D::from_vec(w, h, d, shifted).unwrap();
        let s = Sift3D::new();
        let m = s.compute(&base, &tar);
        assert!(m.len() > 5, "only {} matches", m.len());
        // The matches are a mixture; the *median* displacement is the shift.
        let mut dx: Vec<f32> = m
            .ref_points
            .iter()
            .zip(&m.tar_points)
            .map(|(a, b)| b.x - a.x)
            .collect();
        let mut dy: Vec<f32> = m
            .ref_points
            .iter()
            .zip(&m.tar_points)
            .map(|(a, b)| b.y - a.y)
            .collect();
        dx.sort_by(|a, b| a.partial_cmp(b).unwrap());
        dy.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (mx, my) = (dx[dx.len() / 2], dy[dy.len() / 2]);
        assert!((mx - sx as f32).abs() < 1.0, "median dx {mx}");
        assert!((my - sy as f32).abs() < 1.0, "median dy {my}");
    }

    #[test]
    fn monodirectional_match_removes_many_to_one() {
        // Two reference descriptors identical to each other, and a target set
        // where the nearest is unambiguous. Without the second pass both
        // references would claim the same target.
        let mut a = [0.0f32; DESC3D_LEN];
        let mut b = [0.0f32; DESC3D_LEN];
        let mut c = [0.0f32; DESC3D_LEN];
        a[0] = 1.0;
        b[0] = 1.0;
        c[0] = 1.0;
        c[1] = 0.5;
        let refs = vec![a, b];
        let tars = vec![c];
        let m = monodirectional_match(&refs, &tars, 0.85);
        assert!(m.len() <= 1, "many-to-one survived: {m:?}");
    }

    #[test]
    fn matching_an_empty_set_is_empty() {
        let mut a = [0.0f32; DESC3D_LEN];
        a[0] = 1.0;
        let one = vec![a];
        assert!(monodirectional_match(&[], &one, 0.85).is_empty());
        assert!(monodirectional_match(&one, &[], 0.85).is_empty());
    }

    fn flat_layer(v: f32) -> Layer {
        Layer {
            data: vec![v; 125],
            dim: [5, 5, 5],
            unit: [1.0, 1.0, 1.0],
            octave: 0,
            scale: 1.0,
            max_abs: 1.0,
        }
    }

    /// The two neighbourhoods differ in exactly one way that matters: `Eight`
    /// never looks at a diagonal, so a voxel on a monotone diagonal ridge
    /// passes it and fails the paper's test. That is where the original implementation's 3.4x
    /// larger keypoint count comes from.
    #[test]
    fn eight_neighbours_admits_a_diagonal_ridge_that_twenty_six_rejects() {
        let prev = flat_layer(0.0);
        let mut cur = flat_layer(0.0);
        let next = flat_layer(0.0);
        let centre = 2 * 25 + 2 * 5 + 2;
        cur.data[centre] = 1.0;
        // The (+1, +1, 0) diagonal, which only the 26-neighbour test probes.
        cur.data[centre + 6] = 2.0;

        assert!(
            is_extremum(
                [&prev, &cur, &next],
                1,
                5,
                5,
                centre,
                1.0,
                ExtremumNeighbourhood::Eight
            ),
            "the face-only test should accept a diagonal ridge"
        );
        assert!(
            !is_extremum(
                [&prev, &cur, &next],
                1,
                5,
                5,
                centre,
                1.0,
                ExtremumNeighbourhood::TwentySix
            ),
            "the 26-neighbour test should reject it"
        );
    }

    /// Both modes must compare against the sample at the same position in the
    /// layers either side. Dropping that turns the test into a per-layer one,
    /// which is a real regression this caught: building the offset table as
    /// "the 26 non-origin offsets" for *every* layer silently skipped it.
    #[test]
    fn both_neighbourhoods_compare_across_layers() {
        let centre = 2 * 25 + 2 * 5 + 2;
        let mut prev = flat_layer(0.0);
        let mut cur = flat_layer(0.0);
        let mut next = flat_layer(0.0);
        cur.data[centre] = 1.0;
        prev.data[centre] = 2.0;

        for n in [
            ExtremumNeighbourhood::Eight,
            ExtremumNeighbourhood::TwentySix,
        ] {
            assert!(
                !is_extremum([&prev, &cur, &next], 1, 5, 5, centre, 1.0, n),
                "{n:?} ignored the sample directly below it"
            );
        }

        // And the layer above, symmetrically.
        prev.data[centre] = 0.0;
        next.data[centre] = 2.0;
        for n in [
            ExtremumNeighbourhood::Eight,
            ExtremumNeighbourhood::TwentySix,
        ] {
            assert!(
                !is_extremum([&prev, &cur, &next], 1, 5, 5, centre, 1.0, n),
                "{n:?} ignored the sample directly above it"
            );
        }
    }

    #[test]
    fn the_extremum_test_finds_a_spike_and_rejects_a_plateau() {
        let prev = flat_layer(0.0);
        let mut cur = flat_layer(0.0);
        let next = flat_layer(0.0);
        let centre = 2 * 25 + 2 * 5 + 2;
        cur.data[centre] = 1.0;
        assert!(
            is_extremum(
                [&prev, &cur, &next],
                1,
                5,
                5,
                centre,
                1.0,
                ExtremumNeighbourhood::TwentySix
            ),
            "a lone spike is not being seen as an extremum"
        );
        // A plateau voxel equals its neighbours, so it is neither.
        assert!(
            !is_extremum(
                [&prev, &cur, &next],
                1,
                5,
                5,
                centre - 1,
                0.0,
                ExtremumNeighbourhood::TwentySix
            ),
            "a plateau voxel was accepted"
        );
        // A spike that is only a spatial maximum, but not a scale one: the
        // neighbouring DoG layers also rise there, so the 3-layer test fails.
        let mut prev_hi = flat_layer(0.0);
        prev_hi.data[centre] = 2.0;
        assert!(
            !is_extremum(
                [&prev_hi, &cur, &next],
                1,
                5,
                5,
                centre,
                1.0,
                ExtremumNeighbourhood::TwentySix
            ),
            "the cross-layer comparison is not being applied"
        );
    }

    #[test]
    fn a_tiny_volume_is_refused_rather_than_panicking() {
        for n in [1usize, 2, 3, 5, 8] {
            let vol = Image3D::from_vec(n, n, n, vec![0.5f32; n * n * n]).unwrap();
            let f = Sift3D::new().detect(&vol);
            assert!(
                f.is_empty(),
                "a {n}^3 volume produced {} keypoints",
                f.len()
            );
        }
    }
}
