//! When the reference frame is replaced, and what has to be remembered when it is.
//!
//! # Why a run would ever move its reference
//!
//! A displacement field is measured *against* something.  The default something
//! is one frame for the whole run, which is what makes the field comparable
//! across the run -- every point's `u` is "how far from the reference".
//!
//! That is also its weakness.  The refinement converges from a seed, and the
//! seed's basin is a couple of pixels wide, so as the specimen accumulates
//! displacement the reference and the target drift apart and the correlation
//! eventually has to be re-acquired from scratch on every frame.  Worse, the
//! subsets deform: a specimen that has moved 200 px has also rotated a little,
//! and the affine model of the *reference* subset no longer describes the
//! target's texture.
//!
//! Replacing the reference with a recent frame fixes both -- the target is
//! close to the reference again -- and costs one thing: the field is now
//! measured from a different place, so it is no longer comparable with the
//! frames before the swap.  [`Accumulation`] is what puts that back.
//!
//! # The accumulation is a translation, and the type says so
//!
//! Only `u` and `v` accumulate.  The affine terms (`ux`, `uy`, `vx`, `vy` and
//! the second-order ones) describe the *shape* of the subset and are measured
//! within the subset, so translating the frame they were measured against does
//! not change them -- and a strain field is computed from exactly those terms,
//! which is why a reference swap does not disturb strain.  Accumulating them
//! would add a rotation that was never measured.
//!
//! So [`Offset`] has two fields rather than reusing
//! [`hicorr_core::poi::ShapeVector2D`]: a twelve-field type with ten zeroes
//! invites someone to accumulate the other ten.

use hicorr_core::poi::Poi2D;

/// When the engine should replace its reference frame.
///
/// The decision is a function of how many frames the current reference has
/// served and how well the last one measured -- both of which the caller
/// already has, which is why this is a plain enum with a method rather than a
/// trait or a callback.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum ReferencePolicy {
    /// One reference for the whole run.  The default, and the only behaviour
    /// that existed before this type.
    #[default]
    Never,
    /// Replace it every `n` frames.
    ///
    /// `Every(1)` is the incremental mode: every frame is measured against the
    /// one before it.  It follows large motion best and accumulates the most
    /// drift, because every frame's error is added to the last one's.
    Every(usize),
    /// Replace it when a frame's mean ZNCC falls below this.
    ///
    /// # This is a loss detector, not a quality bar
    ///
    /// The same reading as [`crate::EnginePolicy::reacquire_below`], and for
    /// the same reason: a well-tracked speckle frame sits above 0.95, so a
    /// threshold anywhere below that fires only when tracking has actually
    /// gone.  The cost of firing early is one extra swap -- a frame measured
    /// against a nearer reference, which is never wrong, only differently
    /// referenced -- while the cost of firing late is a frame that converged
    /// to a plausible-looking wrong number.
    Below(f32),
}

impl ReferencePolicy {
    /// Whether the reference should be replaced after a frame that measured
    /// `mean_zncc`, with the current one having served `since_reference` frames.
    ///
    /// `since_reference` is never zero when this is called: it counts the frame
    /// being judged, which has just been measured against the reference.  So
    /// [`ReferencePolicy::Every`] with a period of one means "every frame's
    /// target becomes the next frame's reference", not "swap before measuring
    /// anything".
    pub fn should_swap(self, since_reference: usize, mean_zncc: f32) -> bool {
        match self {
            ReferencePolicy::Never => false,
            // `Every(0)` is not "every frame" -- it is a period of zero, which
            // has no meaning.  Treated as off rather than as a division by
            // zero's cousin, because a configuration value of zero reaching
            // here is a default that was never filled in.
            ReferencePolicy::Every(n) => n > 0 && since_reference >= n,
            // A frame that measured nothing at all reports a mean of zero, so
            // this fires -- which is the wanted answer: a run that has lost
            // every point is exactly the run that should re-reference.
            ReferencePolicy::Below(threshold) => mean_zncc < threshold,
        }
    }

    /// `true` when this policy can never fire, whatever the frames do.
    #[inline]
    pub fn is_never(self) -> bool {
        matches!(self, ReferencePolicy::Never)
    }
}

/// The translation from the run's original reference to the current one, per
/// POI.
///
/// # Why per POI and not one number
///
/// A displacement field is a *field*.  Compensating with a single mean would
/// put the same number on every point, so on a specimen that rotated or bent
/// during the run every point would be wrong by its own deviation from the
/// mean -- small enough to look like noise and structured enough to show up as
/// a strain artefact, which is the worst combination a correction can have.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Accumulation {
    offsets: Vec<Offset>,
}

/// A pure translation, in pixels.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Offset {
    /// Horizontal displacement from the run's original reference.
    pub u: f32,
    /// Vertical displacement from the run's original reference.
    pub v: f32,
}

impl Accumulation {
    /// An accumulation over `pois` points, all zero.
    pub fn new(len: usize) -> Self {
        Accumulation {
            offsets: vec![Offset::default(); len],
        }
    }

    /// How many points it covers.
    #[inline]
    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    /// Whether it covers no points at all.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    /// Whether every offset is still zero.
    ///
    /// Read by the engine to skip the compensation arithmetic entirely on a run
    /// that never swaps -- which is every run under the default policy.
    pub fn is_zero(&self) -> bool {
        self.offsets.iter().all(|o| o.u == 0.0 && o.v == 0.0)
    }

    /// The offset of one point.
    #[inline]
    pub fn offset(&self, index: usize) -> Offset {
        self.offsets.get(index).copied().unwrap_or_default()
    }

    /// Forget everything: the current reference is the run's reference again.
    ///
    /// Zeroes rather than empties.  An emptied accumulation silently does
    /// nothing -- every method takes the shorter of two lengths, so a length of
    /// zero makes `record` and `add_to` no-ops -- and the failure that produces
    /// is "the compensation stopped working after an explicit reference
    /// change", which is exactly the kind of bug that is found a month later.
    pub fn clear(&mut self) {
        for offset in &mut self.offsets {
            *offset = Offset::default();
        }
    }

    /// Resize to `len` points, keeping what is already known.
    ///
    /// A shorter length truncates; a longer one pads with zeroes, which is the
    /// only defensible value for a point whose history was never measured.
    pub fn resize(&mut self, len: usize) {
        self.offsets.resize(len, Offset::default());
    }

    /// Fold a frame's field into the accumulation.
    ///
    /// Called when the reference is replaced by the frame these POIs were
    /// measured from: from that moment the field is relative to the new
    /// reference, and the distance the old reference is away from it is exactly
    /// this frame's field.
    ///
    /// Lengths that disagree are handled by taking the shorter of the two --
    /// silently ignoring a point would leave its offset at whatever it was,
    /// which is worse than not compensating it at all.
    pub fn record(&mut self, pois: &[Poi2D]) {
        let n = self.offsets.len().min(pois.len());
        for (offset, poi) in self.offsets[..n].iter_mut().zip(pois.iter()) {
            offset.u += poi.deformation.u;
            offset.v += poi.deformation.v;
        }
    }

    /// Put the accumulation back onto a field that is relative to the current
    /// reference, making it relative to the run's reference again.
    pub fn add_to(&self, pois: &mut [Poi2D]) {
        let n = self.offsets.len().min(pois.len());
        for (offset, poi) in self.offsets[..n].iter().zip(pois.iter_mut()) {
            poi.deformation.u += offset.u;
            poi.deformation.v += offset.v;
        }
    }

    /// Take the accumulation back off a compensated field.
    ///
    /// The exact inverse of [`Accumulation::add_to`], and it exists because the
    /// engine keeps the *reported* field in its POI vector between frames --
    /// the caller reads it through `Engine::pois` and must not have to know
    /// that a swap happened -- while the correlation needs the field relative
    /// to the current reference.
    pub fn remove_from(&self, pois: &mut [Poi2D]) {
        let n = self.offsets.len().min(pois.len());
        for (offset, poi) in self.offsets[..n].iter().zip(pois.iter_mut()) {
            poi.deformation.u -= offset.u;
            poi.deformation.v -= offset.v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poi(u: f32, v: f32) -> Poi2D {
        let mut p = Poi2D::new(0.0, 0.0);
        p.deformation.u = u;
        p.deformation.v = v;
        // A shape term, to prove it is left alone.
        p.deformation.ux = 0.25;
        p
    }

    #[test]
    fn never_never_swaps() {
        assert!(!ReferencePolicy::Never.should_swap(1, 0.0));
        assert!(!ReferencePolicy::Never.should_swap(1_000_000, 0.0));
        assert!(ReferencePolicy::Never.is_never());
    }

    #[test]
    fn every_fires_on_its_period_and_not_before() {
        let policy = ReferencePolicy::Every(10);
        assert!(!policy.should_swap(9, 1.0));
        assert!(policy.should_swap(10, 1.0));
        assert!(policy.should_swap(11, 1.0));
    }

    #[test]
    fn a_period_of_zero_is_off_rather_than_every_frame() {
        // A period of zero has no meaning; treating it as "every frame" would
        // turn an unfilled default into a run that re-references constantly.
        assert!(!ReferencePolicy::Every(0).should_swap(1, 1.0));
        assert!(!ReferencePolicy::Every(0).should_swap(9999, 1.0));
    }

    #[test]
    fn below_fires_under_the_threshold_and_not_over_it() {
        let policy = ReferencePolicy::Below(0.85);
        assert!(policy.should_swap(1, 0.84));
        assert!(!policy.should_swap(1, 0.85));
        assert!(!policy.should_swap(1, 0.99));
    }

    #[test]
    fn below_fires_on_a_frame_that_measured_nothing() {
        // `mean_zncc` counts an invalid POI as zero, so a frame where nothing
        // measured reports zero -- and that is precisely the frame a run should
        // re-reference on.
        assert!(ReferencePolicy::Below(0.85).should_swap(1, 0.0));
    }

    #[test]
    fn recording_a_field_makes_it_the_offset() {
        let mut acc = Accumulation::new(2);
        acc.record(&[poi(1.5, -0.5), poi(2.0, 0.25)]);
        assert_eq!(acc.offset(0), Offset { u: 1.5, v: -0.5 });
        assert_eq!(acc.offset(1), Offset { u: 2.0, v: 0.25 });
    }

    #[test]
    fn a_second_record_adds_to_the_first() {
        // Two swaps in a run: the second frame's field is relative to the
        // reference the first swap installed, so the offsets add.
        let mut acc = Accumulation::new(1);
        acc.record(&[poi(1.0, 0.0)]);
        acc.record(&[poi(0.5, 0.5)]);
        assert_eq!(acc.offset(0), Offset { u: 1.5, v: 0.5 });
    }

    #[test]
    fn the_offsets_are_per_point_and_not_a_mean() {
        let mut acc = Accumulation::new(3);
        acc.record(&[poi(0.0, 0.0), poi(10.0, 0.0), poi(-10.0, 0.0)]);
        assert_eq!(acc.offset(0).u, 0.0);
        assert_eq!(acc.offset(1).u, 10.0);
        assert_eq!(acc.offset(2).u, -10.0);
    }

    #[test]
    fn adding_and_removing_are_inverses() {
        let mut acc = Accumulation::new(2);
        acc.record(&[poi(3.0, -1.0), poi(0.5, 0.5)]);

        let original = [poi(1.0, 2.0), poi(-4.0, 0.0)];
        let mut field = original;

        acc.add_to(&mut field);
        assert_eq!(field[0].deformation.u, 4.0);
        assert_eq!(field[0].deformation.v, 1.0);
        assert_eq!(field[1].deformation.u, -3.5);
        assert_eq!(field[1].deformation.v, 0.5);

        acc.remove_from(&mut field);
        for (got, want) in field.iter().zip(original.iter()) {
            assert_eq!(got.deformation.u, want.deformation.u);
            assert_eq!(got.deformation.v, want.deformation.v);
        }
    }

    #[test]
    fn the_shape_terms_are_never_touched() {
        // Strain comes from these, and a reference swap is a translation: adding
        // an offset to them would invent a rotation nobody measured.
        let mut acc = Accumulation::new(1);
        acc.record(&[poi(5.0, 5.0)]);

        let mut field = [poi(0.0, 0.0)];
        acc.add_to(&mut field);
        assert_eq!(field[0].deformation.ux, 0.25);
        acc.remove_from(&mut field);
        assert_eq!(field[0].deformation.ux, 0.25);
    }

    #[test]
    fn an_empty_accumulation_changes_nothing() {
        let acc = Accumulation::new(0);
        assert!(acc.is_empty());
        assert!(acc.is_zero());

        let mut field = [poi(1.0, 1.0)];
        acc.add_to(&mut field);
        acc.remove_from(&mut field);
        assert_eq!(field[0].deformation.u, 1.0);
    }

    #[test]
    fn a_zero_accumulation_is_reported_as_such() {
        let mut acc = Accumulation::new(2);
        assert!(acc.is_zero());
        acc.record(&[poi(0.0, 0.0), poi(0.0, 0.0)]);
        assert!(acc.is_zero(), "recording a zero field is still zero");
        acc.record(&[poi(0.0, 1e-9), poi(0.0, 0.0)]);
        assert!(!acc.is_zero());
    }

    #[test]
    fn a_length_mismatch_compensates_the_points_that_exist() {
        // Truncating is the safe direction: a point with no recorded history
        // keeps a zero offset, which is what "not compensated" already means.
        let mut acc = Accumulation::new(3);
        acc.record(&[poi(1.0, 0.0), poi(2.0, 0.0)]);

        let mut field = [poi(0.0, 0.0), poi(0.0, 0.0), poi(0.0, 0.0)];
        acc.add_to(&mut field);
        assert_eq!(field[0].deformation.u, 1.0);
        assert_eq!(field[1].deformation.u, 2.0);
        assert_eq!(field[2].deformation.u, 0.0);
    }

    #[test]
    fn resizing_pads_with_zero_and_truncates() {
        let mut acc = Accumulation::new(1);
        acc.record(&[poi(1.0, 1.0)]);

        acc.resize(3);
        assert_eq!(acc.len(), 3);
        assert_eq!(acc.offset(0), Offset { u: 1.0, v: 1.0 });
        assert_eq!(acc.offset(2), Offset::default());

        acc.resize(1);
        assert_eq!(acc.len(), 1);
    }

    #[test]
    fn clearing_forgets_everything() {
        let mut acc = Accumulation::new(2);
        acc.record(&[poi(1.0, 1.0), poi(1.0, 1.0)]);
        assert!(!acc.is_zero());

        acc.clear();
        assert!(acc.is_zero());
        assert_eq!(
            acc.len(),
            2,
            "clearing zeroes the offsets, it does not drop them"
        );

        // And it still covers the points, so a later record is not a silent
        // no-op.
        acc.record(&[poi(2.0, 0.0), poi(0.0, 0.0)]);
        assert_eq!(acc.offset(0), Offset { u: 2.0, v: 0.0 });
    }
}
