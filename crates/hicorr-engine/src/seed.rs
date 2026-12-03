//! Seeding the guess stage.
//!
//! # Why seeding is the lever that matters
//!
//! The pipeline has two stages, and they behave completely differently:
//!
//! - The **guess** stage (FFT-CC) searches for the correlation peak.  It is what
//!   makes the pipeline work without any prior knowledge, and it is what costs
//!   time on every frame it runs.
//! - The **refinement** (IC-GN) only converges from a seed within a pixel or two
//!   of the answer, and it is by far the more expensive of the two.
//!
//! In a time series the frames are close together -- that is what a frame rate
//! *means* -- so the previous frame's answer is a seed well inside IC-GN's
//! basin, and the guess stage is doing work that is already known.  Seeding the
//! refinement from the previous frame removes the entire guess stage from the
//! steady state.
//!
//! The price is that the pipeline can lose track: a seed is an assumption, and
//! when the specimen moves further than the assumption allows, the refinement
//! converges to something wrong rather than reporting that it could not
//! converge.  That is what the engine's re-acquisition path exists to catch,
//! and why seeding is never enabled without a ZNCC check on the result.
//!
//! # And the pyramid, for when there is no previous frame
//!
//! FFT-CC can only find displacements up to its subset radius -- the peak has to
//! be inside the window it searches -- so a specimen that starts well away from
//! its reference position, or jumps, cannot be acquired at all.  Correlating a
//! downsampled copy extends that range, because the same physical displacement
//! is a proportionally smaller number of coarser pixels.
//!
//! # The mistake that makes a pyramid useless
//!
//! The obvious implementation -- downsample by `f` and scale the subset radius
//! down by `f` too, so the subset covers the same material -- achieves
//! **nothing**.  FFT-CC's search range *is* the subset radius, so shrinking the
//! radius by `f` while the displacement also shrinks by `f` leaves the range in
//! physical pixels exactly where it was.  A 30 px shift is still unfindable.
//!
//! What works is keeping the radius in *coarse* pixels, so a subset of `rx`
//! pixels at factor `f` covers `rx * f` physical pixels and searches that far.
//! The cost is that the coarse subset covers `f` times the material, so it is a
//! coarser measurement -- which is why a coarse level is only ever used to
//! produce a seed, never the answer.
//!
//! # Why the cascade, and why it can descend
//!
//! FFT-CC reports the peak at integer pixel lags, so a level at factor `f`
//! knows the displacement to `±f/2` full-resolution pixels.  At `f = 8` that is
//! `±4 px`, far outside IC-GN's basin, so a single coarse pass cannot seed a
//! fine one.
//!
//! Cascading fixes it.  Each level's `±f/2` error becomes `±1 px` when expressed
//! in the next level's pixels, which is inside that level's own search window,
//! so every step is sound and the seed that finally reaches full resolution is
//! good to about a pixel.  The number of levels is bounded by the geometry --
//! see [`feasible_levels`] -- and what the geometry allows is reported rather
//! than guessed at.

use crate::error::Result;
use hicorr::pipeline::{correlate_2d, Dic2DPlan, InitialGuess};
use hicorr_core::image::Image2D;
use hicorr_core::poi::Poi2D;
use std::sync::Arc;

/// How the engine acquires a frame for which it has no usable seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Seeding {
    /// FFT-CC at full resolution, which is correct and is the default.
    ///
    /// Finds displacements up to roughly the subset radius, and fails visibly
    /// -- the POI comes back invalid -- beyond that.
    #[default]
    Cold,
    /// FFT-CC cascaded down a pyramid, then promoted back to full resolution.
    ///
    /// Extends the acquirable range by `2^levels` at the cost of `levels` extra
    /// correlation passes over progressively smaller images, which together
    /// cost less than one full-resolution pass.  `levels` is clamped to what
    /// the subset radius and the image size can support.
    Pyramid {
        /// How many times to halve.  Zero behaves as [`Seeding::Cold`].
        levels: u32,
    },
}

/// What a pyramid acquisition actually managed to do.
///
/// Returned rather than logged because a caller that asked for four levels and
/// got two -- because the subset is too large for the image -- should be able to
/// see that, and because a silent clamp is how a range problem turns into a
/// mysterious accuracy problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeedOutcome {
    /// Levels actually used, after clamping.
    pub levels: u32,
    /// The coarsest factor, `2^levels`.
    pub factor: usize,
    /// POIs the finest level produced a valid displacement for.
    pub measured: usize,
}

impl SeedOutcome {
    /// Nothing was done: the caller should fall back to a cold acquisition.
    pub fn is_empty(&self) -> bool {
        self.levels == 0
    }
}

/// Halve an image by averaging `2 x 2` blocks.
///
/// # Why a box filter
///
/// Decimating without low-passing first aliases the speckle, and aliased
/// speckle is not merely noisier -- it is a *different pattern*, so the coarse
/// correlation would be measuring the wrong texture.  The filter therefore has
/// to remove what the decimation cannot represent.
///
/// A box is the cheapest filter that does that, and it has the property that
/// matters here: unity DC gain, so the mean intensity of a subset is preserved
/// exactly and the coarse correlation is comparing the same contrast.  A
/// Gaussian would suppress aliasing slightly better in theory, at the cost of a
/// parameter and a wider kernel; the difference is well below the `±1 px`
/// quantisation that limits the cascade anyway.
pub fn downsample(src: &Image2D, factor: usize) -> Image2D {
    let factor = factor.max(1);
    if factor == 1 {
        return src.clone();
    }
    let (w, h) = src.dims();
    // Truncating rather than padding: a partial block at the edge would mix in
    // pixels that the finer level also sees, and the two levels would then be
    // correlating subtly different images.
    let (ow, oh) = (w / factor, h / factor);
    let mut out = Image2D::new(ow, oh);
    let inv = 1.0 / (factor * factor) as f32;

    for oy in 0..oh {
        let row_out = out.row_mut(oy);
        for (ox, slot) in row_out.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for y in 0..factor {
                let row = src.row(oy * factor + y);
                let base = ox * factor;
                for x in 0..factor {
                    acc += row[base + x];
                }
            }
            *slot = acc * inv;
        }
    }
    out
}

/// The downsampled chain: entry `l` is the image reduced by `2^(l + 1)`.
///
/// Successive halving, not direct `2^k` reduction, so that every level is built
/// from the one above it and the filter is applied consistently -- and so the
/// total cost is the geometric sum, about `1.33` times a single halving.
///
/// The levels are `Arc`s because that is what the correlation call wants, and
/// because a level is read by the cascade and then dropped -- sharing it avoids
/// one full copy of every level on the way in.
pub fn downsample_chain(img: &Image2D, levels: u32) -> Vec<Arc<Image2D>> {
    let mut chain = Vec::with_capacity(levels as usize);
    let mut cur = Arc::new(img.clone());
    for _ in 0..levels {
        cur = Arc::new(downsample(&cur, 2));
        chain.push(Arc::clone(&cur));
    }
    chain
}

/// The largest number of halvings this image and subset can support.
///
/// # The one constraint
///
/// Because the subset radius is held constant *in coarse pixels*, a level
/// reduced by `2^k` needs a subset of `2 * rx + 1` pixels to fit inside the
/// reduced image.  So the coarsest level must satisfy
/// `min_side / 2^k >= 2 * rx + 1`, and that single inequality is what bounds
/// the cascade.
///
/// It binds hard.  A 240-pixel-tall image with a 16 px subset allows two levels
/// (a factor of 4), and no more: at a factor of 8 the image is 30 px tall and a
/// 33-px subset does not fit.  This is the honest limit of the technique, and
/// the reason [`SeedOutcome`] reports the levels actually used.
///
/// The *larger* of the two radii is used, since that is the one that has to fit.
pub fn feasible_levels(image: (usize, usize), radius: (i32, i32), requested: u32) -> u32 {
    if requested == 0 {
        return 0;
    }
    let rx = radius.0.max(radius.1).max(0) as usize;
    let needed = 2 * rx + 1;
    let mut side = image.0.min(image.1);
    let mut k = 0u32;
    while k < requested && side / 2 >= needed {
        side /= 2;
        k += 1;
    }
    k
}

/// The median of a slice, sorting it in place.
///
/// For an even count this takes the upper of the two middle values rather than
/// averaging them.  The average would be a displacement that no subset
/// measured, and at a coarse level the point is to pick a value the data
/// actually supports.
fn median(values: &mut [f32]) -> f32 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    values[values.len() / 2]
}

/// Acquire `pois` by cascading FFT-CC down a pyramid, leaving them seeded for a
/// full-resolution refinement.
///
/// On return each POI's `deformation` holds the best full-resolution
/// displacement the cascade found, so a subsequent refinement run with
/// [`InitialGuess::None`] starts from it.
///
/// # Why the coarse levels produce one number instead of a field
///
/// A coarse subset covers `f` times the material a full-resolution one does, so
/// neighbouring coarse subsets overlap heavily and the spread between their
/// answers is noise around a single estimate rather than a displacement field.
/// Taking the median at those levels is therefore not a simplification, it is
/// what the data supports -- and it has a second effect that matters more: the
/// estimate is applied to *every* POI, including the ones too close to an edge
/// to have been measured at that scale at all.  Without that, a grid spanning
/// most of the image would leave its outer POIs unseeded and the pyramid would
/// help only the middle.
///
/// The finest level is the exception.  Its subsets cover only twice the
/// material, its per-POI answers are within about a pixel, and keeping them
/// preserves a displacement field that one global number would flatten.
pub fn pyramid_seed(
    reference: &Arc<Image2D>,
    target: &Arc<Image2D>,
    pois: &mut [Poi2D],
    levels: u32,
    config: &Dic2DPlan,
) -> Result<SeedOutcome> {
    let levels = feasible_levels(reference.dims(), config.subset_radius, levels);
    if levels == 0 || pois.is_empty() {
        return Ok(SeedOutcome {
            levels: 0,
            factor: 1,
            measured: 0,
        });
    }

    let ref_chain = downsample_chain(reference, levels);
    let tar_chain = downsample_chain(target, levels);

    // Reused across levels so the cascade does not allocate per level.
    let mut us: Vec<f32> = Vec::new();
    let mut vs: Vec<f32> = Vec::new();
    let mut measured = 0usize;

    // Coarsest first: `factor` is the reduction of the level being correlated,
    // so `2^levels` down to `2`.
    for l in (0..levels).rev() {
        let factor = 1usize << (l + 1);
        let level = l as usize;

        // The subset radius is the plan's, *in this level's pixels*.  Dividing
        // it by the factor is the obvious thing and it is the mistake that
        // makes a pyramid useless -- see the module documentation.
        let mut plan = config.clone();
        // FFT-CC at every level, including the seeded ones.  A seed shifts the
        // window the search happens in; it does not replace the search.
        // `InitialGuess::None` means "skip the guess stage and refine", which is
        // the step *after* this cascade, not a step within it.
        plan.initial_guess = InitialGuess::Fftcc;

        // `pois[i].deformation` holds the running estimate in *full-resolution*
        // pixels, whichever level produced it, so the conversion to this level's
        // pixels is the same division every iteration.
        let level_pois: Vec<Poi2D> = pois
            .iter()
            .map(|p| {
                let mut q = Poi2D::new(p.location.x / factor as f32, p.location.y / factor as f32);
                q.deformation.u = p.deformation.u / factor as f32;
                q.deformation.v = p.deformation.v / factor as f32;
                q
            })
            .collect();

        let report = correlate_2d(
            Arc::clone(&ref_chain[level]),
            Arc::clone(&tar_chain[level]),
            level_pois,
            &plan,
        )?;

        us.clear();
        vs.clear();
        for q in report.pois.iter().filter(|q| q.is_valid()) {
            us.push(q.deformation.u);
            vs.push(q.deformation.v);
        }
        if us.is_empty() {
            // Nothing at this scale.  Descend with whatever seed we have rather
            // than giving up: a finer level has smaller subsets and may well
            // succeed where this one did not.
            continue;
        }
        measured = us.len();

        if l == 0 {
            // Per-POI, as described above.  `report.pois` is in the same order
            // as `pois`, which is what makes this index-for-index write-back
            // valid.
            debug_assert_eq!(report.pois.len(), pois.len());
            for (p, q) in pois.iter_mut().zip(report.pois.iter()) {
                if q.is_valid() {
                    p.deformation.u = q.deformation.u * factor as f32;
                    p.deformation.v = q.deformation.v * factor as f32;
                }
            }
        } else {
            let gu = median(&mut us);
            let gv = median(&mut vs);
            for p in pois.iter_mut() {
                p.deformation.u = gu * factor as f32;
                p.deformation.v = gv * factor as f32;
            }
        }
    }

    Ok(SeedOutcome {
        levels,
        factor: 1usize << levels,
        measured,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hicorr_core::poi::grid_poi_2d;
    use hicorr_dic::testutil::speckle_seeded;

    fn plan(rx: i32) -> Dic2DPlan {
        Dic2DPlan::with_subset(rx, rx)
    }

    #[test]
    fn a_box_filter_averages_blocks_and_preserves_the_mean() {
        // A 4x4 image of all 8.0 halves to a 2x2 of all 8.0: the filter must not
        // change the level, or the coarse correlation would compare a different
        // contrast from the fine one.
        let img = Image2D::from_vec(4, 4, vec![8.0; 16]).unwrap();
        let small = downsample(&img, 2);
        assert_eq!(small.dims(), (2, 2));
        for v in small.as_slice() {
            assert!((v - 8.0).abs() < 1e-6);
        }
    }

    #[test]
    fn a_box_filter_averages_rather_than_subsamples() {
        // A checkerboard: subsampling would return one of 0 or 10 depending on
        // the phase, averaging returns 5.  This is the aliasing difference the
        // filter exists to make.
        let data: Vec<f32> = (0..4)
            .flat_map(|y| (0..4).map(move |x| if (x + y) % 2 == 0 { 0.0 } else { 10.0 }))
            .collect();
        let img = Image2D::from_vec(4, 4, data).unwrap();
        let small = downsample(&img, 2);
        for v in small.as_slice() {
            assert!((v - 5.0).abs() < 1e-6, "got {v}");
        }
    }

    #[test]
    fn a_chain_halves_successively() {
        let img = Image2D::new(64, 48);
        let chain = downsample_chain(&img, 3);
        assert_eq!(chain.len(), 3);
        assert_eq!(chain[0].dims(), (32, 24));
        assert_eq!(chain[1].dims(), (16, 12));
        assert_eq!(chain[2].dims(), (8, 6));
    }

    #[test]
    fn a_factor_of_one_is_the_original() {
        let img = Image2D::from_vec(4, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        assert_eq!(downsample(&img, 1).as_slice(), img.as_slice());
        // And zero is treated as one rather than dividing by zero.
        assert_eq!(downsample(&img, 0).as_slice(), img.as_slice());
    }

    #[test]
    fn levels_are_bounded_by_the_subset_fitting_in_the_coarse_image() {
        // The rule is `min_side / 2^k >= 2 * rx + 1`, so a 16 px subset needs a
        // 33-px image at the coarsest level.
        assert_eq!(
            feasible_levels((512, 512), (16, 16), 8),
            3,
            "512/8 = 64 >= 33"
        );
        assert_eq!(
            feasible_levels((256, 256), (16, 16), 8),
            2,
            "256/4 = 64 >= 33"
        );
        assert_eq!(
            feasible_levels((240, 240), (16, 16), 8),
            2,
            "240/8 = 30 < 33"
        );
        // A smaller subset fits more times: 512/16 = 32 >= 17.
        assert_eq!(feasible_levels((512, 512), (8, 8), 8), 4);
    }

    #[test]
    fn levels_are_bounded_by_the_shorter_side() {
        // 600 / 4 = 150 >= 129, but 600 / 8 = 75 < 129.
        assert_eq!(feasible_levels((1000, 600), (64, 64), 8), 2);
        // A 20-px side cannot hold a 129-px subset at all.
        assert_eq!(feasible_levels((1000, 20), (64, 64), 8), 0);
    }

    #[test]
    fn the_larger_radius_is_the_one_that_has_to_fit() {
        // An asymmetric subset: it is the 64 that bounds the cascade, not the 4.
        assert_eq!(feasible_levels((512, 512), (4, 64), 8), 1);
    }

    #[test]
    fn a_zero_request_is_zero_levels() {
        assert_eq!(feasible_levels((512, 512), (16, 16), 0), 0);
    }

    #[test]
    fn the_cascade_seeds_a_poi_that_a_full_resolution_pass_cannot_reach() {
        // The point of the pyramid: a displacement of 30 px is nearly twice a
        // 16 px subset radius, so a full-resolution FFT-CC cannot see the peak
        // at all.
        let (w, h) = (256usize, 256usize);
        let reference = Arc::new(speckle_seeded(w, h, 7));
        let target =
            Arc::new(hicorr_dic::testutil::translate_subpixel(&reference, 30.0, -24.0).unwrap());

        let mut pois = grid_poi_2d(80.0, 160.0, 40.0, 80.0, 160.0, 40.0);

        let cold_report = correlate_2d(
            Arc::clone(&reference),
            Arc::clone(&target),
            pois.clone(),
            &plan(16),
        )
        .unwrap();
        let cold_valid = cold_report.pois.iter().filter(|p| p.is_valid()).count();
        assert_eq!(
            cold_valid, 0,
            "the fixture is only meaningful if a full-resolution pass really cannot find this"
        );

        let outcome = pyramid_seed(&reference, &target, &mut pois, 3, &plan(16)).unwrap();
        assert_eq!(
            outcome.levels, 2,
            "256 / 4 = 64 >= 33, but 256 / 8 = 32 < 33"
        );
        assert_eq!(outcome.factor, 4);
        assert!(outcome.measured > 0, "the cascade measured nothing");

        // Every POI, not just the ones the coarse levels could measure: that is
        // what propagating the level's median to the whole set buys, and it is
        // the difference between a pyramid that helps the middle of a grid and
        // one that helps all of it.
        //
        // Note the filter is on the displacement and not on `is_valid()`: a
        // seed carries no ZNCC, so every POI's result is still the
        // out-of-bounds sentinel here.  Validity is the *refinement's* to
        // report, which is why the engine counts it after the refinement and
        // not after the cascade.
        let good = pois
            .iter()
            .filter(|p| {
                (p.deformation.u - 30.0).abs() < 2.0 && (p.deformation.v + 24.0).abs() < 2.0
            })
            .count();
        assert_eq!(
            good,
            pois.len(),
            "the cascade seeded {good} of {} POIs; shifts were {:?}",
            pois.len(),
            pois.iter()
                .map(|p| (p.deformation.u, p.deformation.v))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn the_cascade_leaves_a_seed_a_refinement_can_use() {
        // A displacement *inside* the full-resolution range, where the seed's
        // job is precision rather than range: refine from it and the answer
        // must be the true shift.
        let (w, h) = (256usize, 256usize);
        let reference = Arc::new(speckle_seeded(w, h, 11));
        let target =
            Arc::new(hicorr_dic::testutil::translate_subpixel(&reference, 3.4, -2.1).unwrap());

        let mut pois = grid_poi_2d(80.0, 160.0, 40.0, 80.0, 160.0, 40.0);
        let outcome = pyramid_seed(&reference, &target, &mut pois, 2, &plan(16)).unwrap();
        assert!(outcome.levels >= 1);

        // Refine from the seed alone -- no guess stage -- which is exactly what
        // the engine does on a tracked frame.
        let mut refine = plan(16);
        refine.initial_guess = InitialGuess::None;
        let report =
            correlate_2d(Arc::clone(&reference), Arc::clone(&target), pois, &refine).unwrap();

        let good = report
            .pois
            .iter()
            .filter(|p| {
                (p.deformation.u - 3.4).abs() < 0.05 && (p.deformation.v + 2.1).abs() < 0.05
            })
            .count();
        assert!(
            good * 2 >= report.pois.len(),
            "only {good} of {} POIs refined to the true shift from the pyramid seed",
            report.pois.len()
        );
    }

    #[test]
    fn a_pyramid_the_geometry_cannot_support_reports_zero_levels() {
        // A 32 px radius needs a 65-px image at the coarsest level, which a
        // 64-px image cannot provide even before halving.
        let img = Arc::new(Image2D::new(64, 64));
        let mut pois = vec![Poi2D::new(32.0, 32.0)];
        let outcome = pyramid_seed(&img, &img, &mut pois, 4, &plan(32)).unwrap();
        assert!(outcome.is_empty());
        assert_eq!(outcome.factor, 1);
        assert_eq!(outcome.measured, 0);
    }

    #[test]
    fn an_empty_poi_set_is_not_an_error() {
        let img = Arc::new(Image2D::new(256, 256));
        let mut pois: Vec<Poi2D> = Vec::new();
        let outcome = pyramid_seed(&img, &img, &mut pois, 2, &plan(16)).unwrap();
        assert!(outcome.is_empty());
    }
}
