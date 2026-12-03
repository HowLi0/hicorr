//! Pipeline orchestration: which stages run, in what order, with what
//! parameters.
//!
//! # Why this module exists
//!
//! An algorithm crate can answer "correlate this pair of images". It cannot
//! answer "run this experiment", because that is a sequence of decisions --
//! which guess, how many iterations, whether the strain stage runs, what to do
//! with a point that failed -- and every caller would otherwise reimplement the
//! sequence and get it slightly different. Keeping it here means the CLI, the
//! GUI, a batch job and a script all run the same one.
//!
//! So this is a **layer over the algorithms, not one of them**: a declarative
//! description of a DIC run, plus the code that executes it and reports what
//! happened.
//!
//! ```text
//!   initial guess        refinement          strain
//!   ─────────────        ──────────          ──────
//!   FFT-CC           →   IC-GN / IC-LM   →   local plane fit
//!   feature affine       / Newton          (optional)
//!   caller-provided
//! ```
//!
//! Each stage is a separate type in `hicorr-dic`; the pipeline's job is to
//! order them, seed each from the previous one's output, and turn the raw
//! sentinel values into a summary a caller can act on.
//!
//! # What a report buys you
//!
//! Every stage returns a [`StageReport`].  A DIC run that "worked" but returned
//! 3% of its POIs at `ZNCC = -3` (`out of bounds`) is a different problem from
//! one where the speckle pattern is too fine, and the two are indistinguishable
//! if all you get back is a vector of POIs.  The report separates "did the
//! stage run" from "did it produce anything usable".

use std::sync::Arc;
use std::time::Duration;

// `Instant` comes from `web-time`, not `std`.
//
// On `wasm32-unknown-unknown` there is no clock behind `std::time::Instant`, so
// `Instant::now()` does not return a wrong number -- it panics.  In a browser
// that surfaces as `RuntimeError: unreachable` from `__rust_start_panic` with
// the whole run dead, and the timing is not incidental to the pipeline: every
// stage is timed.  `web-time` is the same type as `std`'s on every native
// target and a `performance.now()`-backed one on wasm, so the call sites below
// do not have to know which they are on.
use web_time::Instant;

use hicorr_core::error::{CorrError, Result};
use hicorr_core::image::{Image2D, Image3D};
use hicorr_core::interp::{Interpolation2D, LocalBspline2D, QuinticBspline2D};
use hicorr_core::poi::{zncc_is_valid, Poi2D, Poi3D, ZNCC_RESET};
use hicorr_core::point::Point2D;
use hicorr_core::subset::SubsetShape;
use hicorr_dic::config::{Dic2D, Dvc3D};
use hicorr_dic::feature::FeatureAffine2D;
use hicorr_dic::fftcc::{Fftcc2D, Fftcc3D};
use hicorr_dic::rgdic::Rgdic2D;
use hicorr_dic::icgn::{Icgn2D1, Icgn2D2, Icgn3D1};
use hicorr_dic::iclm::{Iclm2D1, Iclm2D2};
use hicorr_dic::nr::Nr2D1;
use hicorr_dic::outlier::{reject_2d, OutlierConfig};
use hicorr_dic::strain::{Strain, StrainMode};
// Re-exported because [`StrainConfig`] has fields of these two types. A caller
// that can set `description` must be able to name the choices, and making it
// reach for `hicorr_dic` to do so would be a second dependency for two enums
// that only ever appear inside this crate's own type.
use hicorr_core::gradient::Gradient2D;
pub use hicorr_dic::strain::{StrainApproximation, StrainDescription};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Which interpolant the refinement resamples the target image with.
///
/// Both are cubic B-splines and both are correct; they differ in how the
/// control net is built, and the difference is measurable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Interpolant {
    /// A global truncated-IIR prefilter, giving the mathematically exact
    /// control net: one coefficient per pixel.
    ///
    /// The default. It is exact, it is 4 bytes per pixel, and it is what the
    /// device path is built around.
    #[default]
    Bspline,
    /// The original implementation's local 4x4 bicubic approximation, which inverts the B-spline
    /// collocation matrix on every pixel neighbourhood under a mirror
    /// assumption.
    ///
    /// Provided so that published results can be reproduced: it costs
    /// 64 bytes per pixel and is *approximately* the same interpolant, so
    /// choosing it moves the answer by about a thousandth of a pixel. Measured
    /// on the `oht_cfrp` reference pair, that switch takes the median
    /// disagreement with the original implementation's own output from 1.4e-3 px to 2.2e-4 px --
    /// which is the evidence that the residual difference between the two
    /// implementations *is* the interpolant and not the algorithm.
    ///
    /// The device path does not implement it: its resampler reads a one-value-
    /// per-pixel control net, and this interpolant's coefficients are 4x4
    /// blocks. A plan that asks for both is refused rather than silently served
    /// the other interpolant.
    LocalBspline,
    /// A degree-5 spline: four continuous derivatives, and it reproduces
    /// polynomials up to degree 5 where the cubic stops at 3.
    ///
    /// This is the accuracy setting. It costs a 6x6 stencil instead of 4x4 --
    /// about twice the resampling arithmetic -- and a sixteen-tap prefilter
    /// instead of eight, plus a quintic prefilter of the reference for the
    /// gradient map, because the two have to come from the same basis.
    ///
    /// `examples/subpixel_bias` in the CLI crate prints the bias curve for both
    /// interpolants side by side, so the trade can be checked rather than
    /// assumed.
    ///
    /// The device path has no quintic kernel and refuses it.
    Quintic,
}

impl Interpolant {
    /// The name used in a [`StageReport`] and on the command line.
    pub const fn name(self) -> &'static str {
        match self {
            Interpolant::Bspline => "bspline",
            Interpolant::LocalBspline => "local-bspline",
            Interpolant::Quintic => "quintic",
        }
    }

    /// Every variant, for a caller that has to offer a choice.
    pub const ALL: [Interpolant; 3] = [
        Interpolant::Bspline,
        Interpolant::LocalBspline,
        Interpolant::Quintic,
    ];

    /// Parse the name [`Self::name`] produces.
    ///
    /// The inverse exists so that a name crossing a boundary this crate does not
    /// control -- a command-line flag, a JSON config, a string from a browser --
    /// means the same thing as the name this crate reports. A caller with its
    /// own spelling should map it here rather than matching the variants
    /// itself, or the two spellings will drift.
    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|v| v.name() == s)
    }

    /// Whether `refinement` can use this interpolant for its target image.
    ///
    /// # Why this is a public predicate and not a check inside the refinement
    /// # stage
    ///
    /// It is a rule about a *pair* of settings, so it belongs to neither enum on
    /// its own; it is here because the local interpolant is the one with the
    /// restriction. It is public because a dialog offering both settings has to
    /// state the rule: a form that lets the user pick `local-bspline` with
    /// IC-GN second-order and then fails at the start of a run has thrown the
    /// run away, and a second copy of the rule in the dialog is a second copy to
    /// keep in step.
    ///
    /// [`Interpolant::Bspline`] supports every refinement, including
    /// [`Refinement::None`], which interpolates nothing and therefore cannot be
    /// picky about how.
    pub const fn supports(self, refinement: Refinement) -> bool {
        match self {
            Interpolant::Bspline => true,
            // The schemes the original implementation's published 2D results use. The local
            // interpolant was written to reproduce those numbers and was never
            // extended to the other solvers.
            Interpolant::LocalBspline => {
                matches!(refinement, Refinement::Icgn1 | Refinement::Iclm1)
            }
            // The same two schemes, for the same reason: they are the ones that
            // expose a way to replace their target interpolator.
            Interpolant::Quintic => matches!(refinement, Refinement::Icgn1 | Refinement::Iclm1),
        }
    }
}

/// How the sub-pixel stage refines the integer-pixel guess.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Refinement {
    /// Inverse-compositional Gauss-Newton, first-order shape function.
    ///
    /// The default, and the right answer for most work: the Hessian is built
    /// once per POI from the reference subset and then reused every iteration,
    /// which is what makes IC-GN the fastest of the three.
    #[default]
    Icgn1,
    /// IC-GN with a second-order shape function.
    ///
    /// Needed when the deformation has significant curvature across a subset,
    /// e.g. near a crack tip or a stress concentration.  Costs roughly twice
    /// the per-iteration work of [`Refinement::Icgn1`] and is more prone to
    /// diverging on noisy data, because it fits twelve parameters instead of
    /// six.
    Icgn2,
    /// Inverse-compositional Levenberg-Marquardt, first-order.
    ///
    /// IC-GN plus adaptive damping: the step is shortened when a trial does not
    /// reduce the residual.  Slower per iteration but markedly more robust on
    /// poor initial guesses or low-contrast subsets.  Use it when IC-GN returns
    /// `ZNCC_NOT_CONVERGED` for a meaningful fraction of POIs.
    Iclm1,
    /// IC-LM with a second-order shape function.
    Iclm2,
    /// Forward-additive Newton-Raphson.
    ///
    /// The legacy scheme the original implementation kept for comparison.  It rebuilds and
    /// re-inverts the Hessian every iteration, so it is several times slower
    /// than IC-GN for the same answer.  Provided for parity, not for use.
    Nr1,
    /// Reliability-guided propagation, first-order, in independent tiles.
    ///
    /// One FFT-CC transform per tile seeds a chain that hands every point its
    /// converged neighbour's shape vector, affine terms included, so most points
    /// start sub-pixel instead of integer.  Measured on a 2448 x 2048 frame pair
    /// with 48 x 48 subsets, the sub-pixel work falls by 28 % against a
    /// per-POI FFT-CC seed.
    ///
    /// It is a *refinement*, not a guess, and the distinction is not academic:
    /// propagation needs converged neighbours to copy from, so this stage runs
    /// the iterations itself.  Wiring it as a guess would run them twice.
    ///
    /// Its advantage grows with displacement: FFT-CC can only see a peak inside
    /// its own subset-sized window, while a chain has no such limit as long as
    /// the field is continuous.  On a nearly rigid field -- where the integer
    /// seed is already within half a pixel everywhere -- it is roughly a wash,
    /// and it costs more than a plain per-POI transform.
    Rgdic1,
    /// No refinement: keep the integer-pixel FFT-CC result.
    ///
    /// Useful for a fast preview, and for measuring how much of a run's cost is
    /// the sub-pixel stage.
    None,
}

impl Refinement {
    /// The name used in a [`StageReport`].
    pub const fn name(self) -> &'static str {
        match self {
            Refinement::Icgn1 => "icgn1",
            Refinement::Icgn2 => "icgn2",
            Refinement::Iclm1 => "iclm1",
            Refinement::Iclm2 => "iclm2",
            Refinement::Nr1 => "nr1",
            Refinement::Rgdic1 => "rgdic1",
            Refinement::None => "none",
        }
    }

    /// Every variant, for a caller that has to offer a choice.
    pub const ALL: [Refinement; 7] = [
        Refinement::Icgn1,
        Refinement::Icgn2,
        Refinement::Iclm1,
        Refinement::Iclm2,
        Refinement::Nr1,
        Refinement::Rgdic1,
        Refinement::None,
    ];

    /// Parse the name [`Self::name`] produces; see [`Interpolant::from_name`].
    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|v| v.name() == s)
    }
}

/// How the initial (integer-pixel) guess is produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InitialGuess {
    /// Frequency-domain cross-correlation over the subset.
    ///
    /// The standard choice, and the only one that is both automatic and
    /// accurate to a pixel.
    #[default]
    Fftcc,
    /// Leave whatever the caller put in `Poi2D::deformation`.
    ///
    /// Use this when the POIs were seeded from an external source -- a previous
    /// frame in a time series, an analytical estimate, or a rigid-body model.
    /// The sub-pixel stage's basin of convergence is only a couple of pixels,
    /// so a good seed here is worth a lot.
    None,
    /// Fit an affine map to feature correspondences, then evaluate it per POI.
    ///
    /// Requires [`Dic2DPlan::feature_keypoints`].  This is the feature-guided
    /// path: match keypoints between the two frames, fit one affine transform
    /// over the neighbourhood of each POI, and hand that to the sub-pixel
    /// stage.  It helps when the displacement is large enough that FFT-CC's
    /// subset-sized window cannot see the peak.
    Feature,
}

impl InitialGuess {
    /// The name of the stage this guess produces in a [`Dic2DReport`].
    ///
    /// `InitialGuess::None` produces no stage, so its name is the string that
    /// never appears rather than one that does; it is here so that
    /// [`Self::from_name`] can accept it.
    pub const fn name(self) -> &'static str {
        match self {
            InitialGuess::Fftcc => "fftcc",
            InitialGuess::None => "none",
            InitialGuess::Feature => "feature",
        }
    }

    /// Every variant, for a caller that has to offer a choice.
    pub const ALL: [InitialGuess; 3] = [
        InitialGuess::Fftcc,
        InitialGuess::None,
        InitialGuess::Feature,
    ];

    /// Parse the name [`Self::name`] produces; see [`Interpolant::from_name`].
    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|v| v.name() == s)
    }
}

// ---------------------------------------------------------------------------
// Serialising the named enums
// ---------------------------------------------------------------------------

/// An enum whose variants have one canonical spelling.
///
/// The trait exists so that [`deserialize_named`] can be written once instead of
/// three times. Its shape mirrors the inherent `ALL` / `name` / `from_name` trio
/// the three parameter enums already had, so implementing it is three one-line
/// delegations rather than a second vocabulary.
#[cfg(feature = "serde")]
trait NamedParameter: Copy + 'static {
    /// Every variant, for the error message and for parsing.
    const ALL: &'static [Self];
    /// The canonical spelling of `self`.
    fn name(self) -> &'static str;
    /// Parse the spelling [`Self::name`] produces.
    fn from_name(name: &str) -> Option<Self>;
}

/// Serialise a [`NamedParameter`] as the string [`NamedParameter::name`] gives.
///
/// # Why not `#[derive(Serialize)]`
///
/// A derive spells `LocalBspline` as `"LocalBspline"`, and `rename_all` spells it
/// `"local_bspline"`. Neither is the name this crate reports to `StageReport`, to
/// the command line and to a caller parsing a config, which is `"local-bspline"`.
///
/// [`Interpolant::from_name`]'s own documentation says it exists so that a name
/// crossing a boundary this crate does not control -- "a JSON config" among them
/// -- means the same thing as the name this crate reports, and warns that a
/// caller with its own spelling will drift. A derive would have created exactly
/// that second spelling, in exactly the place the comment warns about.
#[cfg(feature = "serde")]
fn serialize_named<S: serde::Serializer, T: NamedParameter>(
    value: T,
    serializer: S,
) -> core::result::Result<S::Ok, S::Error> {
    serializer.serialize_str(value.name())
}

/// Parse a [`NamedParameter`] from its canonical spelling.
#[cfg(feature = "serde")]
fn deserialize_named<'de, D: serde::Deserializer<'de>, T: NamedParameter>(
    deserializer: D,
) -> core::result::Result<T, D::Error> {
    struct Names<T>(core::marker::PhantomData<T>);

    impl<'de, T: NamedParameter> serde::de::Visitor<'de> for Names<T> {
        type Value = T;

        fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            let mut names = String::new();
            for (index, variant) in T::ALL.iter().enumerate() {
                if index > 0 {
                    names.push_str(", ");
                }
                names.push_str(variant.name());
            }
            write!(f, "one of {names}")
        }

        fn visit_str<E: serde::de::Error>(self, value: &str) -> core::result::Result<T, E> {
            // The variant list goes in the message rather than a bare "unknown
            // variant", because the reader of a hand-edited project file has no
            // other way to learn the spelling: it is not the Rust identifier and
            // it is not `snake_case`.
            let mut names = String::new();
            for (index, variant) in T::ALL.iter().enumerate() {
                if index > 0 {
                    names.push_str(", ");
                }
                names.push_str(variant.name());
            }
            T::from_name(value)
                .ok_or_else(|| E::custom(format!("`{value}` is not one of: {names}")))
        }
    }

    deserializer.deserialize_str(Names(core::marker::PhantomData))
}

#[cfg(feature = "serde")]
impl NamedParameter for Interpolant {
    const ALL: &'static [Self] = &Interpolant::ALL;
    fn name(self) -> &'static str {
        Interpolant::name(self)
    }
    fn from_name(name: &str) -> Option<Self> {
        Interpolant::from_name(name)
    }
}

#[cfg(feature = "serde")]
impl NamedParameter for Refinement {
    const ALL: &'static [Self] = &Refinement::ALL;
    fn name(self) -> &'static str {
        Refinement::name(self)
    }
    fn from_name(name: &str) -> Option<Self> {
        Refinement::from_name(name)
    }
}

#[cfg(feature = "serde")]
impl NamedParameter for InitialGuess {
    const ALL: &'static [Self] = &InitialGuess::ALL;
    fn name(self) -> &'static str {
        InitialGuess::name(self)
    }
    fn from_name(name: &str) -> Option<Self> {
        InitialGuess::from_name(name)
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for Interpolant {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> core::result::Result<S::Ok, S::Error> {
        serialize_named(*self, serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Interpolant {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> core::result::Result<Self, D::Error> {
        deserialize_named(deserializer)
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for Refinement {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> core::result::Result<S::Ok, S::Error> {
        serialize_named(*self, serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Refinement {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> core::result::Result<Self, D::Error> {
        deserialize_named(deserializer)
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for InitialGuess {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> core::result::Result<S::Ok, S::Error> {
        serialize_named(*self, serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for InitialGuess {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> core::result::Result<Self, D::Error> {
        deserialize_named(deserializer)
    }
}

/// Local strain estimation settings.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StrainConfig {
    /// Radius of the neighbourhood used for the local plane fit, in pixels.
    ///
    /// Must be large enough to contain at least `neighbor_min` valid POIs.
    /// A common choice is two to three times the subset radius.
    pub subregion_radius: f32,
    /// Minimum number of valid neighbours required to fit.
    pub neighbor_min: usize,
    /// Which strain measure to report.
    pub description: StrainDescription,
    /// Which finite-difference/plane-fit approximation to use.
    pub approximation: StrainApproximation,
    /// How the strain is obtained. See [`StrainMode`].
    #[cfg_attr(feature = "serde", serde(default))]
    pub mode: StrainMode,
    /// Assumed displacement noise, in pixels, for the modes that cannot
    /// measure their own.
    ///
    /// [`StrainMode::LocalFit`] takes its uncertainty from the fit residual, so
    /// this is unused there. [`StrainMode::ShapeGradient`] has no neighbourhood
    /// and no residual, so its error bar has to be predicted from the noise
    /// level -- and this is that level, used only when the outlier stage did not
    /// run and therefore measured nothing.
    ///
    /// `None` by default: "not supplied". The sigmas then come back `NaN`
    /// rather than as a fabricated zero, which is the same "not measured"
    /// convention the rest of the workspace uses. The pipeline overrides this
    /// with the outlier stage's robust sigma whenever that stage runs, because a
    /// measured number beats an assumed one.
    ///
    /// `Option` rather than a `NaN` sentinel because this struct round-trips
    /// through JSON, and `NaN` is not a JSON number: it serialises to `null` and
    /// then fails to parse back into an `f32`. A plan that cannot be saved and
    /// reloaded is a plan that cannot be shared.
    #[cfg_attr(feature = "serde", serde(default))]
    pub assumed_sigma_u: Option<f32>,
}

impl Default for StrainConfig {
    fn default() -> Self {
        StrainConfig {
            subregion_radius: 40.0,
            neighbor_min: 5,
            description: StrainDescription::default(),
            approximation: StrainApproximation::default(),
            mode: StrainMode::default(),
            assumed_sigma_u: None,
        }
    }
}

impl StrainConfig {
    /// The virtual strain gauge, in pixels: the diameter of the patch a
    /// [`StrainMode::LocalFit`] value is an average over.
    ///
    /// This is the number that sets the strain map's spatial resolution, and it
    /// is `2 * subregion_radius` -- the same quantity the field carries, under a
    /// name that says what it does. Two POIs closer together than this do not
    /// carry independent strain values, whatever their spacing says.
    ///
    /// Meaningless for [`StrainMode::ShapeGradient`], where the gauge is the
    /// subset rather than the neighbourhood.
    pub fn vsg_px(&self) -> f32 {
        2.0 * self.subregion_radius
    }
}

/// Everything needed to run a 2D DIC correlation.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Dic2DPlan {
    /// Subset radii `(rx, ry)` in pixels.
    ///
    /// The single most consequential parameter.  Too small and the subset has
    /// too few speckles to correlate reliably; too large and the deformation
    /// is no longer well approximated by a first-order shape function across
    /// it.  Three to five speckles across the subset is the usual rule.
    ///
    /// This is also what decides how close to an image edge a POI may sit --
    /// see [`Dic2DPlan::edge_margin`].
    pub subset_radius: (i32, i32),
    /// How to produce the integer-pixel guess.
    pub initial_guess: InitialGuess,
    /// Which sub-pixel scheme to run.
    pub refinement: Refinement,
    /// Which interpolant the refinement resamples the target with.
    ///
    /// Almost always [`Interpolant::Bspline`]. See [`Interpolant`] for why the
    /// other one exists and what it costs.
    pub interpolant: Interpolant,
    /// How the subset's pixels are weighted.
    ///
    /// `Rect` is the default and the only shape the device path implements. A
    /// disc drops the corners, which are the pixels where a first-order shape
    /// function fits worst and the ones a subset straddling an ROI boundary
    /// picks up from outside the specimen. It is supported by
    /// [`Refinement::Icgn1`] only; every other scheme correlates a square, and
    /// asking for a disc there is a validation error rather than a silent
    /// substitution.
    #[cfg_attr(feature = "serde", serde(default))]
    pub subset_shape: SubsetShape,
    /// Convergence criterion on the norm of the deformation increment.
    pub convergence: f32,
    /// Iteration cap per POI.
    pub max_iterations: usize,
    /// ZNCC at or above which a POI counts as valid in the report.
    ///
    /// This never discards a displacement: every POI keeps whatever the
    /// refinement found. It does decide (a) the `valid` and `mean_zncc` columns
    /// of a [`StageReport`] and (b) which POIs a strain fit is allowed to use
    /// as neighbours, so it is not purely cosmetic.
    ///
    /// The default of 0.9 assumes the threshold is read off the **refined**
    /// field, where a good POI scores 0.999x. Do not lower it to match the
    /// FFT-CC stage: that ZNCC comes from a *circular* correlation and is
    /// diluted by however much of the subset wraps around, so a perfectly good
    /// FFT-CC point can score 0.8 while the very same point scores 0.9999 after
    /// IC-GN. See [`hicorr_dic::fftcc`].
    pub zncc_threshold: f32,
    /// Strain estimation, or `None` to skip that stage.
    pub strain: Option<StrainConfig>,
    /// Outlier rejection between the refinement and the strain fit.
    ///
    /// `None` skips it, which is what a plan written before this existed reads
    /// as. The stage is worth having on by default for a real measurement: a
    /// correlation that locks onto the wrong speckle peak scores 0.999 and only
    /// its *neighbourhood* says so, and one such point poisons every strain fit
    /// it sits in.
    #[cfg_attr(feature = "serde", serde(default))]
    pub outliers: Option<OutlierConfig>,
    /// Reference/target keypoint pairs for the feature-guided guess.
    ///
    /// Set [`Dic2DPlan::with_feature_keypoints`] rather than assigning this
    /// directly: that also selects [`InitialGuess::Feature`], which is the only
    /// thing that makes these pairs do anything.
    pub feature_keypoints: Option<(Vec<Point2D>, Vec<Point2D>)>,
    /// Whether the correlation stages may use every core.
    ///
    /// D-050 tab 6's 并行处理 POI. Off is a **debugging** setting, not a
    /// performance one: it exists so that a run can be replayed POI by POI when
    /// something in the reduction order is suspected.
    ///
    /// It must not change an answer, and that is a property of the solvers
    /// rather than of this flag: `Dic2D::compute_all` and
    /// `Dic2D::compute_all_serial` give every POI the same work in the same
    /// order, each with its own workspace, so the two differ only in wall time.
    /// There is a test in this module that correlates the same pair both ways
    /// and compares the reports field by field -- because "it should not matter"
    /// is exactly the kind of claim that stops being true quietly.
    ///
    /// The strain stage is not covered: `Strain` has one entry point, and it is
    /// parallel. That is not a gap in the contract -- a plane fit over a
    /// neighbour set is deterministic either way -- but a caller profiling a run
    /// should know which stages this switch actually serialises.
    pub parallel: bool,
    /// Hand each POI the previous frame's answer instead of running its own
    /// transform.
    ///
    /// A batch correlates every frame against the reference independently, which
    /// is path-independent and therefore the right default for a *single* frame.
    /// Across a sequence it is also wasteful: the frame-to-frame increment in a
    /// mechanical test is a few hundredths of a pixel, and the transform is
    /// being asked to rediscover it from an integer guess every time.
    ///
    /// This keeps every POI independent of every *other* POI -- nothing is
    /// propagated, nothing is ordered -- while letting it depend on its own
    /// previous value. Measured on the DIC Challenge tensile sequence, 48x48
    /// subsets, 2891 POIs: 61.7 ms per frame becomes 48.9 ms when every point
    /// has a seed, and the answers agree with the independent run to 0.0005 px
    /// worst case -- a two-thousandth of a pixel, below the measurement's own
    /// noise.
    ///
    /// # The caller has to clear the rejection flag
    ///
    /// A POI that failed carries a negative ZNCC sentinel, and the refinement
    /// refuses a POI whose ZNCC is negative. Carrying it unchanged therefore
    /// makes it fail forever: a batch loses about 1.7 % of its points per frame
    /// and never gets one back (measured: 2665 valid falling to 2490 over ten
    /// frames, still falling). Clearing the sentinel and keeping the deformation
    /// costs nothing -- the point runs inside the pass it was going to run
    /// anyway -- and holds the count flat.
    ///
    /// Defaults to on when an older plan is read: the difference it makes is a
    /// two-thousandth of a pixel, and the alternative is that every saved
    /// project keeps paying 26 % for a transform whose answer it already had.
    #[cfg_attr(feature = "serde", serde(default = "temporal_seed_is_on"))]
    pub temporal_seed: bool,
    /// Retry a frame with SIFT when FFT-CC's match rate collapses.
    ///
    /// The 自适应 switch. It is a *policy*, not a guess: the run starts on
    /// FFT-CC and re-runs a frame with SIFT only when that frame kept less than
    /// half of what the previous one did. Running SIFT on every frame to rescue
    /// the few that need it is the wrong trade -- 1.6 s a frame on a
    /// 2448 x 2048 pair against 5 ms -- so the retry is measured, not predicted.
    ///
    /// Only the stereo path implements it today: a 2D run has no second camera
    /// to cross-check a frame against, and its own guess stage has no retry.
    /// The field lives on the shared plan because the dialog is shared, and a
    /// control that writes a field nothing reads is worse than no control.
    #[cfg_attr(feature = "serde", serde(default = "auto_guess_is_on"))]
    pub auto_guess: bool,
    /// Re-reference the sequence every `n` frames, or never when `None`.
    ///
    /// Correlating a whole sequence against frame zero stops working as soon as
    /// the specimen has moved further than a subset can search, and it does not
    /// degrade gradually -- it stops. On the DIC Challenge tensile sample the
    /// valid count goes 2672, 1774, 814, 73, 0 over frames 12 to 16, because the
    /// displacement leaves FFT-CC's window and no later frame can be found.
    ///
    /// Re-referencing keeps every increment inside the window. The increments
    /// are then composed onto the original reference, so a POI is still a
    /// displacement from frame zero and the strain field is still the strain of
    /// the whole test.
    ///
    /// This is a batch-level policy, not a correlation parameter: `correlate_2d`
    /// never sees it. The caller that owns the loop owns the accumulation.
    #[cfg_attr(feature = "serde", serde(default))]
    pub refresh_every: Option<usize>,
}

impl Default for Dic2DPlan {
    fn default() -> Self {
        Dic2DPlan {
            subset_radius: (20, 20),
            initial_guess: InitialGuess::default(),
            refinement: Refinement::default(),
            interpolant: Interpolant::default(),
            subset_shape: SubsetShape::default(),
            convergence: 1e-4,
            max_iterations: 30,
            zncc_threshold: 0.9,
            // On, not off. The strain field is half of what the measurement is
            // for, and a plan that omits it leaves εxx/εyy/εxy permanently empty
            // in the map's variable list -- which reads as "the software cannot
            // compute strain" rather than "you did not ask for it". The fit is a
            // plane over a pixel-space neighbourhood and costs a few per cent of
            // a frame; `None` here is still reachable from the dialog for a run
            // that only wants displacements.
            outliers: Some(OutlierConfig::default()),
            strain: Some(StrainConfig {
                subregion_radius: 40.0,
                neighbor_min: 5,
                description: StrainDescription::Lagrangian,
                approximation: StrainApproximation::Cauchy,
                mode: StrainMode::LocalFit,
                assumed_sigma_u: Some(0.01),
            }),
            feature_keypoints: None,
            parallel: true,
            temporal_seed: true,
            auto_guess: true,
            // Five, not never. Correlating a thirty-frame tensile test against
            // frame zero produces one valid point by the end; the same sequence
            // with the reference moving every five frames produces 2296. A
            // default that returns nothing is not a conservative default.
            //
            // A plan saved before this field existed still reads as `None`,
            // which is what it was actually doing.
            refresh_every: Some(5),
        }
    }
}

/// Default for [`Dic2DPlan::temporal_seed`] when an older plan is deserialised.
#[allow(dead_code)]
fn temporal_seed_is_on() -> bool {
    true
}

/// [`Dic2DPlan::auto_guess`]'s default for a plan written before the field
/// existed: on, because that is what the stereo path already did.
#[cfg_attr(not(feature = "serde"), allow(dead_code))]
fn auto_guess_is_on() -> bool {
    true
}

impl Dic2DPlan {
    /// A configuration with the given subset radii and everything else default.
    pub fn with_subset(rx: i32, ry: i32) -> Self {
        Dic2DPlan {
            subset_radius: (rx, ry),
            // The outlier filter's neighbourhood is tied to the subset rather
            // than left at the library's default. A filter whose radius is
            // smaller than the lattice spacing finds no neighbours, judges
            // nothing, and reports nothing -- which looks exactly like a clean
            // field. Two and a half subset widths is the same rule the stereo
            // plan uses for its lattice, and it is large enough to be a
            // neighbourhood and small enough not to smooth over a real
            // discontinuity.
            outliers: Some(OutlierConfig::with_radius(
                2.5 * rx.max(ry) as f32,
            )),
            ..Default::default()
        }
    }

    /// Enable strain estimation with a neighbourhood radius of
    /// `subregion_radius` pixels.
    pub fn with_strain(mut self, subregion_radius: f32, neighbor_min: usize) -> Self {
        self.strain = Some(StrainConfig {
            subregion_radius,
            neighbor_min,
            ..Default::default()
        });
        self
    }

    /// Supply the keypoint pairs for the feature-guided initial guess.
    ///
    /// Also selects [`InitialGuess::Feature`], because there is no other reason
    /// to hand over keypoints -- without this, a caller who supplied them but
    /// left `initial_guess` at its [`InitialGuess::Fftcc`] default would get a
    /// successful run that silently ignored their input.
    pub fn with_feature_keypoints(mut self, reference: Vec<Point2D>, target: Vec<Point2D>) -> Self {
        self.feature_keypoints = Some((reference, target));
        self.initial_guess = InitialGuess::Feature;
        self
    }

    /// The smallest distance from an image edge at which a POI can still be
    /// correlated, as `(margin_x, margin_y)`.
    ///
    /// A POI at `(x, y)` is guaranteed to correlate when
    ///
    /// ```text
    /// margin_x <= x <= width  - 1 - margin_x
    /// margin_y <= y <= height - 1 - margin_y
    /// ```
    ///
    /// `max_shift` is the largest displacement you expect, in pixels -- the
    /// sum of the initial guess error and the deformation itself.  For a
    /// first run, the subset radius is a reasonable stand-in.
    ///
    /// The margin is `subset_radius + ceil(max_shift) + 2`, and the trailing
    /// two pixels are the part that is easy to miss: sub-pixel sampling reads
    /// two samples beyond the location it is asked for (see
    /// [`DEFAULT_BORDER`](hicorr_core::interp::DEFAULT_BORDER)), so a grid that
    /// only allows for the radius and the shift comes back with a rim of
    /// `ZNCC = -3` POIs and no other explanation.
    ///
    /// ```no_run
    /// # use hicorr::prelude::*;
    /// let plan = Dic2DPlan::with_subset(20, 20);
    /// let (mx, my) = plan.edge_margin(4.0);
    /// assert_eq!((mx, my), (26, 26));
    ///
    /// // A 640x480 image: build a grid that cannot fail on bounds.
    /// let pois = grid_poi_2d(
    ///     mx as f32,
    ///     (640 - 1 - mx) as f32,
    ///     8.0,
    ///     my as f32,
    ///     (480 - 1 - my) as f32,
    ///     8.0,
    /// );
    /// # let _ = pois;
    /// ```
    pub fn edge_margin(&self, max_shift: f32) -> (i32, i32) {
        let slack = if max_shift.is_finite() && max_shift > 0.0 {
            max_shift.ceil() as i32
        } else {
            0
        };
        let border = hicorr_core::interp::DEFAULT_BORDER as i32;
        let (rx, ry) = self.subset_radius;
        (rx + slack + border, ry + slack + border)
    }

    /// The largest grid an image of `dims` can hold, as inclusive bounds
    /// `(x0, x1, y0, y1)`; `None` when no position can hold a subset.
    ///
    /// The inset is [`Self::edge_margin`] evaluated at the largest shift the
    /// guess stage can produce, which is the subset radius itself: an FFT-CC
    /// peak cannot lie outside the subset it was found in. Each axis uses its
    /// own radius, so a non-square subset insets further in the wider direction
    /// rather than under-reserving the narrower one.
    ///
    /// This is what "automatic POI placement" means here, and it is on the plan
    /// rather than in a caller so that the CLI, a browser page and a test all
    /// place the same grid for the same plan. Pair it with
    /// [`grid_poi_2d`](hicorr_core::poi::grid_poi_2d):
    ///
    /// ```
    /// # use hicorr::prelude::*;
    /// let plan = Dic2DPlan::with_subset(16, 16);
    /// let (x0, x1, y0, y1) = plan.auto_grid_bounds((280, 900)).unwrap();
    /// assert_eq!((x0, x1, y0, y1), (34.0, 245.0, 34.0, 865.0));
    /// let pois = grid_poi_2d(x0, x1, 2.0, y0, y1, 2.0);
    /// assert_eq!(pois.len(), 44_096);
    /// ```
    pub fn auto_grid_bounds(&self, dims: (usize, usize)) -> Option<(f32, f32, f32, f32)> {
        let (rx, ry) = self.subset_radius;
        // One axis at a time: `edge_margin` applies a single `max_shift` to
        // both, and here the shift bound is the radius *of that axis*.
        let (mx, _) = self.edge_margin(rx as f32);
        let (_, my) = self.edge_margin(ry as f32);
        let (w, h) = (dims.0 as i32, dims.1 as i32);
        let (x0, x1) = (mx, w - 1 - mx);
        let (y0, y1) = (my, h - 1 - my);
        if x1 < x0 || y1 < y0 {
            return None;
        }
        Some((x0 as f32, x1 as f32, y0 as f32, y1 as f32))
    }

    /// Reject combinations that cannot work.
    ///
    /// Checked up front rather than at the point of use, so a misconfigured run
    /// fails in microseconds instead of after loading two images and building
    /// FFT plans.
    pub fn validate(&self) -> Result<()> {
        let (rx, ry) = self.subset_radius;
        if rx < 1 || ry < 1 {
            return Err(CorrError::InvalidSubset { rx, ry });
        }
        if self.convergence <= 0.0 || !self.convergence.is_finite() {
            return Err(CorrError::Other(format!(
                "convergence criterion must be finite and positive, got {}",
                self.convergence
            )));
        }
        if self.max_iterations == 0 {
            return Err(CorrError::Other("max_iterations must be at least 1".into()));
        }
        if self.initial_guess == InitialGuess::Feature && self.feature_keypoints.is_none() {
            return Err(CorrError::Other(
                "initial_guess is Feature but no feature_keypoints were supplied".into(),
            ));
        }
        if let Some((r, t)) = &self.feature_keypoints {
            if r.len() != t.len() {
                return Err(CorrError::Other(format!(
                    "{} reference keypoints but {} target keypoints",
                    r.len(),
                    t.len()
                )));
            }
        }
        if !self.subset_shape.is_uniform() && self.refinement != Refinement::Icgn1 {
            return Err(CorrError::Other(format!(
                "a `{}` subset is implemented by IC-GN 1st-order only, but the plan asks for {}",
                self.subset_shape.name(),
                self.refinement.name()
            )));
        }
        if let Some(o) = &self.outliers {
            if !(o.radius.is_finite() && o.radius > 0.0) {
                return Err(CorrError::Other(format!(
                    "outlier radius must be finite and positive, got {}",
                    o.radius
                )));
            }
            if !(o.sigma.is_finite() && o.sigma > 0.0) {
                return Err(CorrError::Other(format!(
                    "outlier threshold must be finite and positive, got {}",
                    o.sigma
                )));
            }
        }
        if let Some(s) = &self.strain {
            if !(s.subregion_radius.is_finite() && s.subregion_radius > 0.0) {
                return Err(CorrError::Other(format!(
                    "strain subregion_radius must be finite and positive, got {}",
                    s.subregion_radius
                )));
            }
            if s.neighbor_min < 3 {
                return Err(CorrError::Other(format!(
                    "strain neighbor_min must be at least 3 for a plane fit, got {}",
                    s.neighbor_min
                )));
            }
        }
        Ok(())
    }

    /// The first thing that stops this plan running on a device, if anything.
    ///
    /// `None` means the device path accepts the plan (once [`Self::validate`]
    /// has too). The order is the order [`check_device_plan`] reports in, so a
    /// caller that shows one conflict at a time shows the same one the run
    /// would have failed with.
    ///
    /// Available without the `gpu` feature on purpose. These are statements
    /// about the *plan*, not about whether this build can execute one, and a
    /// dialog has to state them whichever build it is in: the plan it writes
    /// goes into a project file that a build with the device path may open.
    pub fn device_conflict(&self) -> Option<DeviceConflict> {
        if self.refinement != Refinement::Icgn1 {
            return Some(DeviceConflict::Refinement);
        }
        if self.subset_radius.0 != self.subset_radius.1 {
            return Some(DeviceConflict::NonSquareSubset);
        }
        if self.interpolant != Interpolant::Bspline {
            return Some(DeviceConflict::Interpolant);
        }
        if !self.subset_shape.is_uniform() {
            return Some(DeviceConflict::SubsetShape);
        }
        None
    }
}

/// Something the device path cannot do.
///
/// # Why this is a public predicate rather than three checks inside the device
/// # path
///
/// Each of these is a rule about a *pair* of plan fields, and the dialog that
/// edits them is where the user can still do something about it. Stating the
/// rules a second time there would be a second copy to keep in step, and the
/// failure mode of a drift is a form that accepts a plan the run then refuses --
/// after the images have been read, which is the expensive way to find out.
///
/// See [`Dic2DPlan::device_conflict`] for which plan each variant describes, and
/// [`DeviceConflict::message`] for the wording the run and the dialog share.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceConflict {
    /// The device path implements IC-GN first-order only.
    Refinement,
    /// The device derives every sample's row and column from one `nx`, so a
    /// batch may not mix shapes, and a plan carries one radius pair for every
    /// POI.
    NonSquareSubset,
    /// The device resampler reads a one-value-per-pixel control net, and the
    /// local interpolant's coefficients are 4x4 blocks.
    Interpolant,
    /// The device kernels reduce unweighted, so a masked subset has no kernel.
    SubsetShape,
}

impl DeviceConflict {
    /// The sentence the device path reports, and the dialog shows.
    ///
    /// Built from the plan so that it can name the value that is wrong --
    /// "the plan asks for `iclm2`" is actionable in a way that "the refinement
    /// is wrong" is not -- and kept in one place so the two cannot word the same
    /// conflict differently.
    pub fn message(self, plan: &Dic2DPlan) -> String {
        match self {
            DeviceConflict::Refinement => format!(
                "the device path implements IC-GN 1st-order only, but the plan asks for {}",
                plan.refinement.name()
            ),
            // Not a limitation of the kernels -- they take `rx` and `ry`
            // separately -- but of the batch.
            DeviceConflict::NonSquareSubset => {
                "the device path needs square subsets; set subset_radius.0 == .1".into()
            }
            // Serving the local interpolant would need a second kernel and a
            // 16x larger upload. Refused rather than silently substituted,
            // because a caller asking for `local-bspline` is doing so to match a
            // published number.
            DeviceConflict::Interpolant => format!(
                "the device path implements the `{}` interpolant only, but the plan asks for `{}`",
                Interpolant::Bspline.name(),
                plan.interpolant.name()
            ),
            // A weighted subset needs weighted reductions in the kernels. The
            // CPU path has them; the device path does not, and a device run that
            // silently correlated a square would report a different strain from
            // the same project on another machine.
            DeviceConflict::SubsetShape => format!(
                "the device path correlates rectangular subsets only, but the plan asks for `{}`",
                plan.subset_shape.name()
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------

/// The threshold used to score the FFT-CC stage.
///
/// Zero, because `zncc_is_valid` is `z > 0.0`, so this counts exactly the POIs
/// that produced a number instead of a sentinel. It is deliberately not
/// [`Dic2DPlan::zncc_threshold`]: the FFT-CC score is the peak of a circular
/// correlation and is diluted by the wrapped fraction of the subset, so a good
/// point can sit near 0.8 while scoring 0.9999 after refinement. Judging the
/// guess against the refinement threshold would label every POI invalid and
/// make the stage report useless.
pub(crate) const ZNCC_GUESS_THRESHOLD: f32 = 0.0;

/// What one stage of a pipeline did.
#[derive(Debug, Clone, PartialEq)]
pub struct StageReport {
    /// Stage name, e.g. `"fftcc"` or `"icgn1"`.
    pub stage: &'static str,
    /// Number of POIs the stage was given.
    pub pois: usize,
    /// POIs whose ZNCC cleared `zncc_threshold`.
    pub valid: usize,
    /// POIs the stage did not produce a usable result for.
    ///
    /// That is either a negative sentinel -- `-3` out of bounds, `-4` not
    /// converged, `-2` RANSAC inconsistent -- or the `0.0` of a POI the stage
    /// never reached, since [`zncc_is_valid`] requires a positive value.
    ///
    /// Worth watching: this is the count that failed for a *reason*, as opposed
    /// to simply scoring badly.
    pub rejected: usize,
    /// Mean ZNCC over the valid POIs, or `0.0` if there were none.
    ///
    /// **Not comparable between stages.** The FFT-CC stage reports the peak of
    /// a *circular* correlation, which is diluted by however much of the subset
    /// wraps around, so a good point can score 0.8 there and 0.9999 after
    /// refinement. Read the trend down a column, not across a row.
    pub mean_zncc: f32,
    /// Minimum ZNCC over the valid POIs.
    pub min_zncc: f32,
    /// Maximum ZNCC over the valid POIs.
    pub max_zncc: f32,
    /// Mean `Poi2D::result.feature` over the POIs the stage fitted.
    ///
    /// Only the feature-guided stage fills this in -- it is the size of the
    /// RANSAC consensus set, and therefore the number that tells you whether
    /// the neighbour search radius or `neighbor_min` needs changing. Every
    /// other stage leaves it at `0.0`, because every other stage has a ZNCC
    /// instead.
    pub mean_features: f32,
    /// Wall-clock time for the stage.
    pub elapsed: Duration,
}

impl StageReport {
    /// Fraction of POIs that came out valid, in `0..=1`.
    pub fn valid_fraction(&self) -> f32 {
        if self.pois == 0 {
            return 0.0;
        }
        self.valid as f32 / self.pois as f32
    }

    pub(crate) fn from_zncc(
        stage: &'static str,
        znccs: impl Iterator<Item = f32>,
        threshold: f32,
        elapsed: Duration,
    ) -> Self {
        let (mut count, mut valid, mut rejected) = (0usize, 0usize, 0usize);
        let (mut sum, mut min, mut max) = (0.0f64, f32::INFINITY, f32::NEG_INFINITY);
        for z in znccs {
            count += 1;
            if !zncc_is_valid(z) {
                rejected += 1;
                continue;
            }
            if z >= threshold {
                valid += 1;
            }
            sum += z as f64;
            min = min.min(z);
            max = max.max(z);
        }
        let good = count - rejected;
        StageReport {
            stage,
            pois: count,
            valid,
            rejected,
            mean_zncc: if good == 0 {
                0.0
            } else {
                (sum / good as f64) as f32
            },
            min_zncc: if good == 0 { 0.0 } else { min },
            max_zncc: if good == 0 { 0.0 } else { max },
            mean_features: 0.0,
            elapsed,
        }
    }

    /// Build the report for the feature-guided initial guess.
    ///
    /// This stage does not correlate anything: it fits an affine map to nearby
    /// keypoint correspondences and writes the *deformation*.  On success it
    /// leaves `zncc` at [`ZNCC_RESET`], so scoring it with
    /// [`StageReport::from_zncc`] would report `valid: 0, rejected: all` for a
    /// run that worked perfectly.
    ///
    /// What it can report is how many POIs got a fit and how large the
    /// consensus set was -- which is the diagnostic that matters, because the
    /// two ways this stage fails
    /// ([`ZNCC_FEATURE_INSUFFICIENT`](hicorr_core::poi::ZNCC_FEATURE_INSUFFICIENT)
    /// and
    /// [`ZNCC_RANSAC_INCONSISTENT`](hicorr_core::poi::ZNCC_RANSAC_INCONSISTENT))
    /// are both fixed by changing the search radius or `neighbor_min`.
    fn from_feature(pois: &[Poi2D], elapsed: Duration) -> Self {
        let (mut valid, mut rejected) = (0usize, 0usize);
        let mut sum_features = 0.0f64;
        for p in pois {
            if p.result.zncc == ZNCC_RESET {
                valid += 1;
                sum_features += p.result.feature as f64;
            } else {
                rejected += 1;
            }
        }
        StageReport {
            stage: "feature",
            pois: pois.len(),
            valid,
            rejected,
            mean_zncc: 0.0,
            min_zncc: 0.0,
            max_zncc: 0.0,
            mean_features: if valid == 0 {
                0.0
            } else {
                (sum_features / valid as f64) as f32
            },
            elapsed,
        }
    }

    /// Build the report for a strain stage, which produces no ZNCC at all.
    ///
    /// `fitted` is what [`hicorr_dic::strain::Strain::compute_2d`] and its
    /// siblings return.
    pub(crate) fn for_strain(pois: usize, fitted: usize, elapsed: Duration) -> Self {
        StageReport::for_count("strain", pois, fitted, elapsed)
    }

    /// Build the report for the outlier stage.
    ///
    /// `valid` is the points still trusted and `rejected` the blunders, so the
    /// two columns mean the same thing here as they do for a correlation stage
    /// -- which is what lets one table describe a run that has both.
    pub(crate) fn for_outliers(
        pois: usize,
        report: hicorr_dic::outlier::OutlierReport,
        elapsed: Duration,
    ) -> Self {
        StageReport {
            stage: "outliers",
            pois,
            valid: report.checked.saturating_sub(report.rejected),
            rejected: report.rejected,
            mean_zncc: 0.0,
            min_zncc: 0.0,
            max_zncc: 0.0,
            mean_features: 0.0,
            elapsed,
        }
    }

    /// Build the report for a stage that produces a count rather than a ZNCC.
    ///
    /// `fitted` is how many POIs the stage produced a usable answer for --
    /// coordinates, a strain tensor, whatever the stage's output is.
    pub(crate) fn for_count(
        stage: &'static str,
        pois: usize,
        fitted: usize,
        elapsed: Duration,
    ) -> Self {
        StageReport {
            stage,
            pois,
            valid: fitted,
            rejected: pois - fitted,
            mean_zncc: 0.0,
            min_zncc: 0.0,
            max_zncc: 0.0,
            mean_features: 0.0,
            elapsed,
        }
    }
}

/// The result of a 2D pipeline run.
#[derive(Debug, Clone, PartialEq)]
pub struct Dic2DReport {
    /// The POIs, in the order they were supplied.
    pub pois: Vec<Poi2D>,
    /// One entry per stage that ran, in execution order.
    pub stages: Vec<StageReport>,
}

impl Dic2DReport {
    /// The report for a named stage.
    pub fn stage(&self, name: &str) -> Option<&StageReport> {
        self.stages.iter().find(|s| s.stage == name)
    }

    /// Total wall-clock time across every stage.
    pub fn total_elapsed(&self) -> Duration {
        self.stages.iter().map(|s| s.elapsed).sum()
    }

    /// How many POIs ended up valid.
    pub fn valid_count(&self) -> usize {
        self.pois.iter().filter(|p| p.is_valid()).count()
    }

    /// The strain field's uncertainty, or `None` if no point has one.
    ///
    /// `None` means "the run did not produce error bars", not "the error bars
    /// are zero". It happens when no strain stage ran, when every fit was
    /// singular, or when the mode predicts its sigma from a noise level nobody
    /// supplied.
    pub fn strain_uncertainty(&self) -> Option<hicorr_core::poi::StrainUncertainty> {
        hicorr_core::poi::StrainUncertainty::of(self.pois.iter().map(|p| &p.strain_quality))
    }
}

// ---------------------------------------------------------------------------
// 2D pipeline
// ---------------------------------------------------------------------------

/// Run the full 2D DIC stage sequence over `pois`.
///
/// `pois` is consumed by value and returned inside the result, so a caller that
/// wants to keep the input can clone it -- but the common case is to build the
/// grid, run it, and read the answers, and threading `&mut` through four stages
/// for that is noise.
///
/// Stages run in the order the configuration implies:
///
/// 1. `fftcc` -- skipped when [`InitialGuess::None`], which is also the only
///    case where the caller's own `deformation` survives to the next stage.
/// 2. `feature` -- only for [`InitialGuess::Feature`].
/// 3. the refinement named by [`Dic2DPlan::refinement`].
/// 4. `strain` -- only when [`Dic2DPlan::strain`] is set.
///
/// The images are wrapped in [`Arc`] once and shared with every stage, which is
/// what lets the stages' internal rayon loops borrow them without copying.
pub fn correlate_2d(
    reference: Arc<Image2D>,
    target: Arc<Image2D>,
    pois: Vec<Poi2D>,
    config: &Dic2DPlan,
) -> Result<Dic2DReport> {
    correlate_2d_inner(reference, None, target, pois, config)
}

/// Correlate with a global (finite-element) field instead of per-POI subsets.
///
/// # What is different
///
/// [`correlate_2d`] solves each POI independently and then differentiates the
/// field. This solves for a nodal displacement field over the whole region at
/// once, so every pixel constrains every node it touches and the strain is the
/// analytic derivative of that field. See [`hicorr_global`] for why that trade is
/// worth making.
///
/// `element_size` is the mesh's element size in pixels, and it is the analogue of
/// the virtual strain gauge: a strain value is an average over one element, so
/// two values closer together than `element_size` are not independent. It is
/// reported in the stage table so a map cannot be read without it.
///
/// # The guess
///
/// A Gauss-Newton solve is only valid near its starting point, and a nodal field
/// that starts at zero cannot represent a displacement of more than a pixel or
/// so. So the POIs are given an integer-pixel guess first -- the same FFT-CC stage
/// the subset pipeline uses -- and the nodal field is initialised from it by
/// shape-function-weighted averaging. Without that, a rigid translation of five
/// pixels does not converge at all.
///
/// # What it returns
///
/// The same [`Dic2DReport`] as [`correlate_2d`], so a caller can switch methods
/// without changing anything downstream. The strain comes from the field's
/// derivative rather than from a neighbourhood fit, and `strain_quality` says so:
/// `neighbours = 1` and `sigma = NaN`, because a global fit has no per-point
/// residual to report.
pub fn correlate_2d_global(
    reference: Arc<Image2D>,
    target: Arc<Image2D>,
    pois: Vec<Poi2D>,
    element_size: f32,
    mut global: hicorr_global::GlobalPlan,
) -> Result<Dic2DReport> {
    if !(element_size >= 2.0) {
        return Err(CorrError::Other(format!(
            "global DIC: element size must be at least 2 px, got {element_size}"
        )));
    }
    if pois.is_empty() {
        return Err(CorrError::Other("global DIC: no POIs".into()));
    }

    // The mesh spans the POIs, plus half an element so that a POI on the
    // boundary is inside an element rather than on its edge.
    let mut x0 = f32::INFINITY;
    let mut y0 = f32::INFINITY;
    let mut x1 = f32::NEG_INFINITY;
    let mut y1 = f32::NEG_INFINITY;
    for p in &pois {
        x0 = x0.min(p.x());
        y0 = y0.min(p.y());
        x1 = x1.max(p.x());
        y1 = y1.max(p.y());
    }
    let pad = 0.5 * element_size;
    let (x0, y0, x1, y1) = (x0 - pad, y0 - pad, x1 + pad, y1 + pad);
    let nx = (((x1 - x0) / element_size).round() as usize).max(1);
    let ny = (((y1 - y0) / element_size).round() as usize).max(1);
    let mesh = hicorr_global::Mesh::grid(x0, y0, x1, y1, nx, ny);

    let mut stages = Vec::new();
    let mut pois = pois;

    // The guess stage, with a subset the size of an element: large enough to
    // find the peak, small enough that a strain gradient across it is not
    // averaged into the integer answer.
    let radius = (0.5 * element_size).round().max(4.0) as i32;
    run_guess(
        &reference,
        &target,
        &mut pois,
        Guess {
            kind: InitialGuess::Fftcc,
            subset_radius: (radius, radius),
            feature_keypoints: None,
            parallel: true,
        },
        &mut stages,
    )?;

    // Initialise the nodal field from the guesses.
    let mut nodal = vec![[0.0f32; 2]; mesh.node_count()];
    let mut weight = vec![0.0f32; mesh.node_count()];
    for p in &pois {
        let Some(element) = mesh.element_of(hicorr_core::point::Point2D::new(p.x(), p.y())) else {
            continue;
        };
        let corners = mesh.elements[element];
        let coords: Vec<hicorr_core::point::Point2D> = corners
            .iter()
            .map(|&n| mesh.nodes[n as usize])
            .collect();
        let e = hicorr_global::Element::new(&coords);
        let Some((xi, eta)) = e.reference_coordinates(hicorr_core::point::Point2D::new(p.x(), p.y()))
        else {
            continue;
        };
        let n = hicorr_global::Element::shape(xi, eta);
        for k in 0..4 {
            let node = corners[k] as usize;
            nodal[node][0] += n[k] * p.deformation.u;
            nodal[node][1] += n[k] * p.deformation.v;
            weight[node] += n[k];
        }
    }
    for (i, w) in weight.iter().enumerate() {
        if *w > 1e-6 {
            nodal[i][0] /= w;
            nodal[i][1] /= w;
        }
    }

    // A negative smoothing weight would make the regulariser concave, which is
    // a different problem rather than a smaller one.
    if !(global.smoothing >= 0.0) {
        global.smoothing = 0.0;
    }
    let dic = hicorr_global::GlobalDic::new(reference, target, mesh, global)?;
    let t0 = Instant::now();
    let report = dic.solve_from(&nodal, &mut pois)?;
    stages.push(StageReport::for_count(
        "global",
        report.pixels,
        report.points,
        t0.elapsed(),
    ));

    Ok(Dic2DReport { pois, stages })
}

/// A reference image together with the gradient map derived from it.
///
/// A batch correlates every frame against the same reference, and the gradient
/// of that reference is the same map every time. Building it once turns 5.2 ms
/// of a 62 ms frame into one pointer copy -- 8 % on a 2448 x 2048 image, for a
/// structure whose whole content is "the thing that did not change".
pub struct ReferenceCache {
    image: Arc<Image2D>,
    gradient: Arc<Gradient2D>,
}

impl ReferenceCache {
    /// Compute the gradient map for `image`.
    ///
    /// This is the cost the cache exists to pay once. A caller that already has
    /// the map -- read back from a project, or carried across a reference change
    /// -- has no way to hand it in, because the field that would carry it is the
    /// one this constructor fills.
    pub fn new(image: Arc<Image2D>) -> Self {
        let gradient = Arc::new(Gradient2D::compute(&image));
        ReferenceCache { image, gradient }
    }

    /// The image the map was computed from.
    pub fn image(&self) -> &Arc<Image2D> {
        &self.image
    }
}

/// [`correlate_2d`] against a reference whose gradient is already known.
pub fn correlate_2d_cached(
    cache: &ReferenceCache,
    target: Arc<Image2D>,
    pois: Vec<Poi2D>,
    config: &Dic2DPlan,
) -> Result<Dic2DReport> {
    correlate_2d_inner(
        cache.image.clone(),
        Some(cache.gradient.clone()),
        target,
        pois,
        config,
    )
}

fn correlate_2d_inner(
    reference: Arc<Image2D>,
    gradient: Option<Arc<Gradient2D>>,
    target: Arc<Image2D>,
    mut pois: Vec<Poi2D>,
    config: &Dic2DPlan,
) -> Result<Dic2DReport> {
    config.validate()?;
    let mut stages = Vec::with_capacity(4);
    let threshold = config.zncc_threshold;

    run_guess(
        &reference,
        &target,
        &mut pois,
        Guess::of(config),
        &mut stages,
    )?;

    run_refinement(
        &reference,
        &target,
        &mut pois,
        Refine {
            reference_gradient: gradient,
            ..Refine::of(config)
        },
        threshold,
        &mut stages,
    )?;

    let measured_sigma = run_outliers(&mut pois, config, &mut stages);
    run_strain(&mut pois, config, threshold, measured_sigma, &mut stages);

    Ok(Dic2DReport { pois, stages })
}

/// What the integer-pixel guess stage needs.
///
/// Shared by the 2D and stereo pipelines so that both run the *same* guess.  A
/// second copy would be a second definition of what a refinement is seeded
/// with, and the difference would show up as a small disagreement in the answer
/// rather than as a bug.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Guess<'a> {
    /// How to produce the guess.
    pub kind: InitialGuess,
    /// Subset radii the guess works over.
    pub subset_radius: (i32, i32),
    /// Reference/target keypoint pairs, for [`InitialGuess::Feature`].
    pub feature_keypoints: Option<&'a (Vec<Point2D>, Vec<Point2D>)>,
    /// Whether the POI queue may be split across cores.
    pub parallel: bool,
}

impl<'a> Guess<'a> {
    /// The guess a 2D plan asks for.
    pub(crate) fn of(plan: &'a Dic2DPlan) -> Self {
        Guess {
            kind: plan.initial_guess,
            subset_radius: plan.subset_radius,
            feature_keypoints: plan.feature_keypoints.as_ref(),
            parallel: plan.parallel,
        }
    }
}

/// What the sub-pixel refinement stage needs.
///
/// Split out for the same reason as [`Guess`]: the stereo pipeline refines
/// three different matches, and one of them is against a different image pair
/// from the other two.
#[derive(Debug, Clone)]
pub(crate) struct Refine {
    /// What to file this stage's report under.
    ///
    /// A scheme name is not enough on its own in the stereo pipeline, which
    /// runs the same scheme against three different image pairs and has to be
    /// able to tell them apart in the stage table.
    pub label: &'static str,
    /// Which scheme to run.
    pub kind: Refinement,
    /// Subset radii, in pixels.
    pub subset_radius: (i32, i32),
    /// Convergence criterion on the increment's norm.
    pub convergence: f32,
    /// Iteration cap per POI.
    pub max_iterations: usize,
    /// Which interpolant the solver resamples the target with.
    pub interpolant: Interpolant,
    /// How the subset's pixels are weighted.
    pub subset_shape: SubsetShape,
    /// Whether the POI queue may be split across cores.
    ///
    /// See [`Dic2DPlan::parallel`]. This selects between
    /// `Dic2D::compute_all` and `Dic2D::compute_all_serial`, which are required
    /// to produce the same answer.
    pub parallel: bool,
    /// A reference gradient map the caller already has, or `None` to compute
    /// one.
    ///
    /// A batch correlates every frame against the same reference, and the
    /// gradient of that reference does not change between frames. Computing it
    /// once and handing it in saves 5.2 ms of a 62 ms frame on a 2448 x 2048
    /// image.
    ///
    /// Only the IC-GN first-order path takes it. The other solvers compute their
    /// own, because none of them is the default and a cached map that only some
    /// stages honour is a difference in the answer waiting to be blamed on
    /// something else.
    pub reference_gradient: Option<Arc<Gradient2D>>,
}

impl Refine {
    /// The refinement a 2D plan asks for.
    pub(crate) fn of(plan: &Dic2DPlan) -> Self {
        Refine {
            label: plan.refinement.name(),
            kind: plan.refinement,
            subset_radius: plan.subset_radius,
            convergence: plan.convergence,
            max_iterations: plan.max_iterations,
            interpolant: plan.interpolant,
            subset_shape: plan.subset_shape,
            parallel: plan.parallel,
            reference_gradient: None,
        }
    }
}

/// The sub-pixel refinement stage, shared by the 2D and stereo pipelines.
///
/// `threshold` is only used to score the stage's report, not to accept or
/// reject anything.
/// Correlate a POI queue in parallel, or one POI at a time.
///
/// # Why this goes through a local trait
///
/// `FeatureAffine2D` exposes `compute_all` and `compute_all_serial` inherently
/// and does not implement `hicorr_dic::config::Dic2D`: its per-POI work is an
/// affine fit rather than a subset correlation, so the trait's
/// `compute(poi, ws)` signature does not describe it. A bound on `Dic2D` would
/// therefore exclude exactly the stage whose per-POI cost varies most, which is
/// the one a serial replay is most useful on.
///
/// The two methods are otherwise identical in signature, so [`Dic2DQueue`] is
/// declared here and implemented for all seven solvers in one stroke below. Two
/// one-line methods per solver is not worth a macro's indirection; seven
/// solvers is.
///
/// # Why not a one-thread rayon pool
///
/// Because the point of the switch is reproducibility, and a pool still pays
/// rayon's split/join per chunk and still moves a POI to another thread. The
/// serial entry point runs the whole queue on the calling thread, which is what
/// a debugger stepping through POI 900 needs.
fn run_queue<S>(parallel: bool, pois: &mut [Poi2D], solver: &S)
where
    S: Dic2DQueue,
{
    if parallel {
        solver.compute_all(pois);
    } else {
        solver.compute_all_serial(pois);
    }
}

/// The two ways to correlate a queue of POIs.
///
/// See [`run_queue`] for why this is a local trait rather than a bound on
/// `hicorr_dic::config::Dic2D`.
trait Dic2DQueue {
    /// Correlate the queue across every core.
    fn compute_all(&self, pois: &mut [Poi2D]);
    /// Correlate the queue on the calling thread.
    fn compute_all_serial(&self, pois: &mut [Poi2D]);
}

/// Implement [`Dic2DQueue`] for a solver that has the two methods.
///
/// `$trait_path` is spelled out at the call site because `FeatureAffine2D`'s two
/// methods are inherent: forwarding them through the `Dic2D` trait would not
/// compile, and forwarding them by a plain method call would resolve to the
/// trait where both exist, making the two arms below mean different things for
/// different solvers.
macro_rules! dic2d_queue_via_trait {
    ($($solver:ty),* $(,)?) => {
        $(
            impl Dic2DQueue for $solver {
                fn compute_all(&self, pois: &mut [Poi2D]) {
                    Dic2D::compute_all(self, pois);
                }
                fn compute_all_serial(&self, pois: &mut [Poi2D]) {
                    Dic2D::compute_all_serial(self, pois);
                }
            }
        )*
    };
}

dic2d_queue_via_trait!(Fftcc2D, Icgn2D1, Icgn2D2, Iclm2D1, Iclm2D2, Nr2D1);

impl Dic2DQueue for FeatureAffine2D {
    fn compute_all(&self, pois: &mut [Poi2D]) {
        FeatureAffine2D::compute_all(self, pois);
    }
    fn compute_all_serial(&self, pois: &mut [Poi2D]) {
        FeatureAffine2D::compute_all_serial(self, pois);
    }
}

/// The volumetric counterpart of [`run_queue`].
///
/// A separate trait rather than a generic one over the POI type: `Dic2D` and
/// `Dvc3D` take different POIs and different workspaces, and the two queue
/// runners are five lines each. A shared abstraction would be larger than the
/// duplication it removed.
fn run_queue_3d<S>(parallel: bool, pois: &mut [Poi3D], solver: &S)
where
    S: Dvc3DQueue,
{
    if parallel {
        solver.compute_all(pois);
    } else {
        solver.compute_all_serial(pois);
    }
}

/// The two ways to correlate a queue of voxels; see [`run_queue`].
trait Dvc3DQueue {
    /// Correlate the queue across every core.
    fn compute_all(&self, pois: &mut [Poi3D]);
    /// Correlate the queue on the calling thread.
    fn compute_all_serial(&self, pois: &mut [Poi3D]);
}

impl Dvc3DQueue for Fftcc3D {
    fn compute_all(&self, pois: &mut [Poi3D]) {
        Dvc3D::compute_all(self, pois);
    }
    fn compute_all_serial(&self, pois: &mut [Poi3D]) {
        Dvc3D::compute_all_serial(self, pois);
    }
}

impl Dvc3DQueue for Icgn3D1 {
    fn compute_all(&self, pois: &mut [Poi3D]) {
        Dvc3D::compute_all(self, pois);
    }
    fn compute_all_serial(&self, pois: &mut [Poi3D]) {
        Dvc3D::compute_all_serial(self, pois);
    }
}

pub(crate) fn run_refinement(
    reference: &Arc<Image2D>,
    target: &Arc<Image2D>,
    pois: &mut [Poi2D],
    settings: Refine,
    threshold: f32,
    stages: &mut Vec<StageReport>,
) -> Result<()> {
    if settings.kind == Refinement::None {
        return Ok(());
    }
    let (rx, ry) = settings.subset_radius;
    let (conv, stop) = (settings.convergence, settings.max_iterations as i32);
    let (r, t) = (reference, target);
    let mut interp = target_interpolant(settings.interpolant, t, settings.kind)?;
    // Each arm builds one concrete type and runs it.  A boxed trait object
    // would be shorter, but the trait is generic over its workspace and the
    // hot loop is inside `compute_all`; keeping the type concrete is what
    // keeps it inlinable.
    // The reference gradient has to come from the same basis as the target
    // interpolation, or IC-GN is stepping with one operator's Hessian and
    // another's residual: measured, a quintic target with a central-difference
    // gradient stalls at 6e-5 px after 200 iterations, where the matching
    // gradient converges in four. Built once per run, not per frame.
    let reference_gradient = if settings.interpolant == Interpolant::Quintic {
        // Always from the quintic's own basis, even when the caller handed in a
        // cached map: a cached central-difference gradient is exactly the
        // mismatch this exists to avoid. The cost is one quintic prefilter of
        // the reference per run, which the accuracy setting can afford.
        let mut q = QuinticBspline2D::new(reference.clone());
        q.prepare();
        Some(Arc::new(q.gradient_map()))
    } else {
        settings.reference_gradient.clone()
    };
    let t0 = Instant::now();
    match settings.kind {
        Refinement::Icgn1 => {
            let mut d = match interp.take() {
                Some(i) => Icgn2D1::builder()
                    .images(r.clone(), t.clone())
                    .subset(rx, ry)
                    .iteration(conv, stop)
                    .interpolation(i)
                    .shape(settings.subset_shape)
                    .build()?,
                None => Icgn2D1::builder()
                    .images(r.clone(), t.clone())
                    .subset(rx, ry)
                    .iteration(conv, stop)
                    .shape(settings.subset_shape)
                    .build()?,
            };
            d.prepare_with(reference_gradient.clone())?;
            run_queue(settings.parallel, pois, &d);
        }
        Refinement::Icgn2 => {
            let mut d = Icgn2D2::new(r.clone(), t.clone(), rx, ry, conv, stop)?;
            d.prepare_with(reference_gradient.clone())?;
            run_queue(settings.parallel, pois, &d);
        }
        Refinement::Iclm1 => {
            let mut d = Iclm2D1::new(r.clone(), t.clone(), rx, ry, conv, stop)?;
            if let Some(i) = interp.take() {
                d.set_interpolation(i);
            }
            d.prepare()?;
            run_queue(settings.parallel, pois, &d);
        }
        Refinement::Iclm2 => {
            let mut d = Iclm2D2::new(r.clone(), t.clone(), rx, ry, conv, stop)?;
            d.prepare()?;
            run_queue(settings.parallel, pois, &d);
        }
        Refinement::Nr1 => {
            let mut d = Nr2D1::new(r.clone(), t.clone(), rx, ry, conv, stop)?;
            d.prepare()?;
            run_queue(settings.parallel, pois, &d);
        }
        Refinement::Rgdic1 => {
            // No `prepare` and no `run_queue`: the seeder builds its own
            // refinement, and its output *is* the answer -- the chain has
            // already run the iterations this stage would otherwise repeat.
            let mut d = Rgdic2D::new(r.clone(), t.clone(), rx, ry)?;
            d.set_iteration(conv, stop);
            d.set_parallel(settings.parallel);
            if let Some(i) = interp.take() {
                d.set_interpolation(i);
            }
            d.seed(pois)?;
        }
        Refinement::None => unreachable!("guarded above"),
    }
    // `target_interpolant` refuses a request the chosen solver cannot honour,
    // so a leftover here would mean a solver silently ran the default
    // interpolant while the plan asked for the other one.
    debug_assert!(
        interp.is_none(),
        "a plan's interpolant was silently dropped"
    );
    stages.push(StageReport::from_zncc(
        settings.label,
        pois.iter().map(|p| p.result.zncc),
        threshold,
        t0.elapsed(),
    ));
    Ok(())
}

/// Stages 1 and 2: produce an integer-pixel guess in `pois`.
///
/// Extracted so that the device-backed entry point runs the *same* guess. A
/// second copy would be a second definition of what the refinement stage is
/// seeded with, and the difference would show up as a small disagreement in the
/// answer rather than as a bug.
pub(crate) fn run_guess(
    reference: &Arc<Image2D>,
    target: &Arc<Image2D>,
    pois: &mut [Poi2D],
    guess: Guess<'_>,
    stages: &mut Vec<StageReport>,
) -> Result<()> {
    // --- stage 1: integer-pixel guess ------------------------------------
    if guess.kind == InitialGuess::Fftcc {
        let (rx, ry) = guess.subset_radius;
        let mut fftcc = Fftcc2D::new(reference.clone(), target.clone(), rx, ry)?;
        fftcc.prepare()?;
        let t0 = Instant::now();
        run_queue(guess.parallel, pois, &fftcc);
        // Not `threshold`. FFT-CC reports the peak of a *circular*
        // correlation, which is diluted by the part of the subset that wraps
        // around, so a good point routinely scores below 0.9 -- scoring this
        // stage against the refinement threshold would report every POI as
        // invalid. The only thing this stage can honestly say about a POI is
        // whether it produced a number at all, which is exactly what a
        // threshold of zero tests: `zncc_is_valid` is `z > 0.0`.
        stages.push(StageReport::from_zncc(
            "fftcc",
            pois.iter().map(|p| p.result.zncc),
            ZNCC_GUESS_THRESHOLD,
            t0.elapsed(),
        ));
    }

    // --- stage 2: feature-guided affine ----------------------------------
    if guess.kind == InitialGuess::Feature {
        let (kp_ref, kp_tar) = guess.feature_keypoints.cloned().expect("validated above");
        let (rx, ry) = guess.subset_radius;
        let mut feature = FeatureAffine2D::new(rx, ry);
        feature.set_keypoints(kp_ref, kp_tar)?;
        feature.prepare()?;
        let t0 = Instant::now();
        run_queue(guess.parallel, pois, &feature);
        stages.push(StageReport::from_feature(pois, t0.elapsed()));
    }
    Ok(())
}

/// Stage 4: the local plane fit.
///
/// Extracted for the same reason as [`run_guess`].
/// Reject displacements that disagree with their neighbourhood.
///
/// Runs between the refinement and the strain fit, because that is the only
/// place it helps: after the refinement, so the field exists; before the strain
/// fit, so a blunder never enters a neighbour's plane.
/// Returns the robust sigma the filter measured, which is the field's own
/// noise floor and therefore the best available input for a stage that has to
/// *predict* its uncertainty instead of estimating it.
fn run_outliers(
    pois: &mut [Poi2D],
    config: &Dic2DPlan,
    stages: &mut Vec<StageReport>,
) -> Option<f32> {
    let o = config.outliers.as_ref()?;
    let t0 = Instant::now();
    let report = reject_2d(pois, o);
    // A stage that judged nothing did not run: an empty queue, or a field with
    // no usable correlation, should not add a row to the table.
    if report.checked == 0 {
        return None;
    }
    stages.push(StageReport::for_outliers(pois.len(), report, t0.elapsed()));
    report.sigma.is_finite().then_some(report.sigma)
}

fn run_strain(
    pois: &mut [Poi2D],
    config: &Dic2DPlan,
    threshold: f32,
    measured_sigma: Option<f32>,
    stages: &mut Vec<StageReport>,
) {
    if let Some(s) = &config.strain {
        let mut strain = Strain::new(s.subregion_radius, s.neighbor_min);
        strain.set_description(s.description);
        strain.set_approximation(s.approximation);
        strain.set_zncc_threshold(threshold);
        // The shape-gradient mode cannot estimate its own noise -- it has no
        // neighbourhood and therefore no residual -- so it is told. The outlier
        // stage's robust sigma is the same quantity measured on the same field,
        // which is why it is preferred over the plan's nominal value; when the
        // stage did not run the plan's value stands, and when that is unset the
        // sigmas come back `NaN` rather than as a fabricated zero.
        strain.set_sigma_u(
            measured_sigma
                .or(s.assumed_sigma_u)
                .unwrap_or(f32::NAN),
        );
        strain.set_subset_radius(config.subset_radius.0 as f32);
        let t0 = Instant::now();
        let fitted = match s.mode {
            StrainMode::LocalFit => {
                strain.prepare_2d(pois);
                strain.compute_2d(pois)
            }
            // No neighbourhood is prepared, because none is read. Preparing one
            // would build a kd-tree whose cost the stage's own timing then
            // attributed to the strain pass.
            StrainMode::ShapeGradient => strain.compute_shape_gradient_2d(pois),
        };
        stages.push(StageReport::for_strain(pois.len(), fitted, t0.elapsed()));
    }
}

/// Build the target interpolator a plan asks for, or `None` for the default.
///
/// `None` rather than a boxed default, so the solver constructs its own -- the
/// concrete type stays inside the solver, which is where the inlining matters.
///
/// # Why this refuses some combinations
///
/// Only `Icgn2D1` and `Iclm2D1` expose a way to replace their interpolator. The
/// second-order and Newton-Raphson solvers build theirs internally, and rather
/// than add a seam to each of them for a switch that exists to reproduce one
/// published table, an unsupported combination is an error. A silent fallback
/// would be the worst outcome: the run would look fine and the comparison would
/// be against the wrong interpolant.
fn target_interpolant(
    kind: Interpolant,
    target: &Arc<Image2D>,
    refinement: Refinement,
) -> Result<Option<Box<dyn Interpolation2D>>> {
    if !kind.supports(refinement) {
        // The list of schemes that *would* work is derived from the same
        // predicate that made the decision, rather than written out. A
        // hand-written list is a list that can disagree with the rule, and this
        // message is what a user reads while deciding what to change.
        let usable: Vec<&str> = Refinement::ALL
            .iter()
            .filter(|r| kind.supports(**r))
            .map(|r| r.name())
            .collect();

        return Err(CorrError::Other(format!(
            "`{}` is not selectable for the {} solver; it is available for {}, which are the \
             schemes the original implementation's published 2D results use. Drop the interpolant choice, or \
             switch the refinement.",
            kind.name(),
            refinement.name(),
            usable.join(" and ")
        )));
    }

    match kind {
        Interpolant::Bspline => Ok(None),
        Interpolant::LocalBspline => Ok(Some(Box::new(LocalBspline2D::new(Arc::clone(target))))),
        Interpolant::Quintic => Ok(Some(Box::new(QuinticBspline2D::new(Arc::clone(target))))),
    }
}

/// The same run as [`correlate_2d`], with both correlation stages on a CUDA
/// device.
///
/// Available only with the `gpu` feature. The caller owns the device and passes
/// it in, rather than this function opening one, because opening a device and
/// compiling the kernels costs tens of milliseconds and a caller running many
/// image pairs wants to pay it once.
///
/// # What this moves to the device
///
/// Both correlation stages: the FFT-CC integer-pixel guess and the IC-GN
/// refinement. They share one upload of the image pair, so the only traffic in
/// a run is the POI coordinates in and the results out. On a measured
/// 30 000-POI run over the original implementation specimen this is a 2.5x end-to-end speedup
/// before the guess moved, and the guess was 42% of what remained.
///
/// The strain fit stays on the CPU. It is a per-POI least-squares over a
/// neighbourhood rather than a batched stencil, so it has no natural device
/// shape, and it is a small fraction of a run.
///
/// # What stays on the host, and why
///
/// The reference's gradient map and the target's B-spline control net. Both are
/// `O(width * height)`, built once per image pair, and read once -- the cost is
/// outside the per-POI loop entirely, so moving them would trade a fixed
/// millisecond for a kernel that runs once.
///
/// # Which guesses it supports
///
/// [`InitialGuess::Fftcc`] runs on the device. [`InitialGuess::Feature`] falls
/// back to the CPU feature-guided affine, because no device kernel implements
/// it; the stage table still says `feature`, so a caller can see which engine
/// ran. [`InitialGuess::None`] skips the stage, as on the CPU.
///
/// # Errors
///
/// Fails if the plan asks for anything other than [`Refinement::Icgn1`], which
/// is the only scheme the device implements, or for a non-square subset, which
/// one launch cannot express. It does **not** silently fall back to the CPU: a
/// caller who selected the device path and got a CPU result would have no way
/// to tell, and would reasonably read the timing as a device timing.
#[cfg(feature = "gpu")]
pub fn correlate_2d_on_device(
    reference: Arc<Image2D>,
    target: Arc<Image2D>,
    pois: Vec<Poi2D>,
    config: &Dic2DPlan,
    device: &mut hicorr_gpu::GpuPipeline2D,
) -> Result<Dic2DReport> {
    check_device_plan(config)?;

    // The device is given the same gradient map the CPU solver would build, so
    // the two engines are looking at one definition of the problem rather than
    // two that happen to agree today. One upload covers both stages.
    //
    // The target's control net is *not* built here any more. It used to be --
    // `Bspline2D::prepare` over the whole image, then upload -- and on a
    // 1024x1024 frame that was 4.70 ms of a 10.72 ms frame, the largest single
    // item in it, spent computing a number the device could derive from an
    // image it was about to receive anyway. The bus sees the same four bytes
    // per pixel either way; the host just stops doing the arithmetic.
    //
    // Every line of this is per-*call*, which for a time series means
    // per-*frame* -- and only the target is genuinely new. The gradient map is
    // a property of the reference, which does not change across a series, so a
    // frame that goes through here sends about 8 bytes per pixel it did not
    // have to. See [`DeviceSeries2D`] for the same run with the reference side
    // uploaded once, and [`GpuPipeline2D::set_pair`] for the split it is built
    // on.
    let (w, h) = reference.dims();
    let grad = Gradient2D::compute(&reference);
    device.set_pair(hicorr_gpu::GpuPair2D {
        reference: reference.as_slice(),
        target: target.as_slice(),
        gx: &grad.gx,
        gy: &grad.gy,
        width: w,
        height: h,
    })?;

    run_device_stages(device, &reference, &target, pois, config)
}

/// The checks the device path makes before it touches a device.
///
/// Factored out so that a one-shot pair and a series frame are held to exactly
/// the same rules.  A second copy of these would be a second place for the two
/// entry points to disagree about what the device can do, and the disagreement
/// would surface as a plan that works through one and is refused by the other.
#[cfg(feature = "gpu")]
fn check_device_plan(config: &Dic2DPlan) -> Result<()> {
    config.validate()?;
    match config.device_conflict() {
        Some(conflict) => Err(CorrError::Other(conflict.message(config))),
        None => Ok(()),
    }
}

/// A device with one reference frame resident, for a time series.
///
/// # Why this exists
///
/// [`correlate_2d_on_device`] is built for a *pair*: every call computes the
/// reference's gradients and uploads the reference image, its two gradient
/// planes and the target's control net.  That is right for a one-shot
/// correlation and wrong for a sequence, where the reference is the frame
/// everything is measured against and does not change.
///
/// Measured on an RTX 4070, the reference side of that upload is about 12 bytes
/// per pixel per frame, plus the gradient computation, and together they came
/// to roughly **2.4 ms per megapixel per frame** -- more than the correlation
/// itself.  On a 1-megapixel camera at 100 fps that is 2.4 ms of every frame
/// spent sending the device data it already has.
///
/// # What it does not change
///
/// The numbers.  This runs the same stage sequence the pair entry point runs,
/// over the same uploaded planes; the only difference is *when* the
/// reference-side planes are sent.  The tests assert that the two entry points
/// agree sample for sample, because an optimisation that quietly moved the
/// answer by a hundredth of a pixel would be invisible here and decisive in a
/// strain field.
#[cfg(feature = "gpu")]
pub struct DeviceSeries2D {
    device: hicorr_gpu::GpuPipeline2D,
    /// The resident reference, or `None` before one is set.
    ///
    /// Held as an `Arc` rather than copied: the caller already owns the image,
    /// so this shares those pixels instead of duplicating them, and it is what
    /// the [`InitialGuess::Feature`] fallback needs -- that path runs on the
    /// CPU and reads the reference directly, so a series that dropped it could
    /// not serve the one guess the device does not implement.
    reference: Option<Arc<Image2D>>,
}

#[cfg(feature = "gpu")]
impl std::fmt::Debug for DeviceSeries2D {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceSeries2D")
            .field("dims", &self.dims())
            .field("has_reference", &self.has_reference())
            .field("reference_uploads", &self.device.reference_uploads())
            .field("device", &self.device_info().name)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "gpu")]
impl DeviceSeries2D {
    /// Open a device and pay its one-time warm-up.
    ///
    /// The warm-up happens here rather than on the first frame because it is
    /// about 100 ms of driver work, and leaving it in the frame loop would make
    /// the first frame's latency a number about the driver rather than about
    /// the measurement.
    pub fn open() -> Result<Self> {
        let mut device = hicorr_gpu::GpuPipeline2D::new()?;
        device.warm_up()?;
        Ok(DeviceSeries2D::from_device(device))
    }

    /// Wrap a device the caller has already opened and warmed up.
    ///
    /// # Why this exists
    ///
    /// [`DeviceSeries2D::open`] reports through [`CorrError`], which keeps
    /// "there is no device" matchable as [`CorrError::Unavailable`] but drops
    /// the accelerator's own error type.  A caller that reports device failures
    /// in its own vocabulary -- the engine's `EngineError::Device` is one --
    /// opens the device itself so it keeps the [`hicorr_gpu::GpuError`], and
    /// hands the result over here.
    ///
    /// The device is taken as-is: no warm-up is performed, and a device that
    /// has not been warmed up will report its first launch inside whichever
    /// stage happens to run first.
    pub fn from_device(device: hicorr_gpu::GpuPipeline2D) -> Self {
        DeviceSeries2D {
            device,
            reference: None,
        }
    }

    /// What the device says about itself.
    pub fn device_info(&self) -> &hicorr_gpu::DeviceInfo {
        self.device.device_info()
    }

    /// The device underneath, for a caller that wants the stage entry points.
    pub fn device(&self) -> &hicorr_gpu::GpuPipeline2D {
        &self.device
    }

    /// The device underneath, mutably.
    pub fn device_mut(&mut self) -> &mut hicorr_gpu::GpuPipeline2D {
        &mut self.device
    }

    /// Make `reference` the resident reference, uploading its side once.
    ///
    /// The gradients are computed and sent here, and the reference image is
    /// sent to both stages, so nothing about the reference is touched again
    /// until this is called with a different frame.
    pub fn set_reference(&mut self, reference: Arc<Image2D>) -> Result<()> {
        let (w, h) = reference.dims();
        let grad = Gradient2D::compute(&reference);
        self.device
            .set_reference(reference.as_slice(), &grad.gx, &grad.gy, w, h)?;
        self.reference = Some(reference);
        Ok(())
    }

    /// The resident reference, if there is one.
    pub fn reference(&self) -> Option<&Arc<Image2D>> {
        self.reference.as_ref()
    }

    /// Whether a reference has been set.
    pub fn has_reference(&self) -> bool {
        self.reference.is_some()
    }

    /// The size of the resident reference, or `(0, 0)`.
    pub fn dims(&self) -> (usize, usize) {
        match &self.reference {
            Some(r) => r.dims(),
            None => (0, 0),
        }
    }

    /// Correlate one target against the resident reference.
    ///
    /// Uploads the target side only: the target image, about 4 bytes per pixel.
    /// Its control net is derived on the device rather than built here and sent,
    /// which is the same traffic and none of the host's pass over every pixel.
    ///
    /// A second copy goes up for the guess stage, and only on a frame that will
    /// run it -- the plan's `initial_guess` is what decides, so a temporal frame
    /// sends half of what a cold one does.
    pub fn correlate(
        &mut self,
        target: Arc<Image2D>,
        pois: Vec<Poi2D>,
        config: &Dic2DPlan,
    ) -> Result<Dic2DReport> {
        check_device_plan(config)?;
        let reference = self.reference.clone().ok_or_else(|| {
            CorrError::Other("set_reference must be called before the first target".into())
        })?;
        let (w, h) = reference.dims();
        if target.dims() != (w, h) {
            // Refused rather than resampled: the two stages read the target
            // index-for-index against the reference, so a mismatch produces a
            // plausible field rather than an error, and the caller would have
            // no way to tell it apart from a bad correlation.
            return Err(CorrError::Other(format!(
                "the resident reference is {w}x{h} but this target is {}x{}",
                target.dims().0,
                target.dims().1
            )));
        }
        // Whether the guess stage will run is the plan's answer, and it is the
        // same condition `run_device_stages` branches on below -- derived once
        // here so the upload and the launch cannot disagree.  On a temporal
        // frame it is `false`, and the guess's copy of the target is then four
        // bytes per pixel of bus traffic that nothing reads.
        let guess = matches!(config.initial_guess, InitialGuess::Fftcc);
        self.device.set_target(target.as_slice(), w, h, guess)?;

        run_device_stages(&mut self.device, &reference, &target, pois, config)
    }
}

/// Everything after the uploads: the plan, the stages and the report.
///
/// Split out so that a one-shot pair and a series frame run *the same code*.
/// The alternative -- a second copy for the series -- would be a second place
/// for the device path's semantics to drift, and the two would then be compared
/// by the numbers they produce rather than by their source.
#[cfg(feature = "gpu")]
fn run_device_stages(
    device: &mut hicorr_gpu::GpuPipeline2D,
    reference: &Arc<Image2D>,
    target: &Arc<Image2D>,
    mut pois: Vec<Poi2D>,
    config: &Dic2DPlan,
) -> Result<Dic2DReport> {
    let mut stages = Vec::with_capacity(4);
    let threshold = config.zncc_threshold;
    let (rx, ry) = config.subset_radius;

    // The plan's limits, not the device's defaults: a caller comparing the two
    // paths must be comparing the same question.
    *device.config_mut() = hicorr_gpu::GpuIcgnConfig {
        convergence: config.convergence,
        max_iterations: config.max_iterations as i32,
    };

    // Build the cuFFT plans the guess stage will ask for, before anything is
    // timed.
    //
    // `GpuPipeline2D::warm_up` cannot do this on its own: it correlates a single
    // POI at an 8x8 subset, so the plan it leaves cached is for a shape and a
    // batch no real run uses, and the guess stage then builds its own plan
    // inside the stage that is being timed.  A plan costs about a hundred
    // milliseconds and does not shrink with the grid, so on an RTX 4070 the
    // device reported 109 ms of FFT-CC for 729 POIs and 144 ms for 44944 -- a
    // 61x range of work inside a 1.3x range of time, and slower than the CPU
    // everywhere below roughly a hundred thousand POIs.
    //
    // It belongs here rather than in the caller because only here is the image
    // pair guaranteed to be resident, and the plan a run needs depends on the
    // image bounds as much as on the radius.  After the first call this is a
    // cache lookup, so a live pipeline pays it once.
    if matches!(config.initial_guess, InitialGuess::Fftcc) {
        device.prewarm(&pois, rx, ry)?;
    }

    // --- stage 1: the integer-pixel guess ---------------------------------
    match config.initial_guess {
        InitialGuess::Fftcc => {
            let (_, elapsed) = device.guess(&mut pois, rx, ry)?;
            // Scored against `ZNCC_GUESS_THRESHOLD`, not `threshold` -- see
            // `run_guess` for why a circular correlation peak cannot be read
            // against the refinement's bar.
            stages.push(StageReport::from_zncc(
                "fftcc-device",
                pois.iter().map(|p| p.result.zncc),
                ZNCC_GUESS_THRESHOLD,
                elapsed,
            ));
        }
        // No device kernel for the feature-guided guess; `run_guess` runs it on
        // the CPU and names the stage `feature`, so the table still says which
        // engine did the work.
        InitialGuess::Feature => {
            run_guess(reference, target, &mut pois, Guess::of(config), &mut stages)?;
        }
        InitialGuess::None => {}
    }

    // --- stage 3, on the device -------------------------------------------
    // `u0`/`v0` are the guess the refinement started from, so they have to be
    // read before the device overwrites the deformation with its answer.
    let initial: Vec<(f32, f32)> = pois
        .iter()
        .map(|p| (p.deformation.u, p.deformation.v))
        .collect();

    let (results, elapsed) = device.refine(&pois, rx, ry)?;

    for ((poi, r), (u0, v0)) in pois.iter_mut().zip(&results).zip(initial) {
        poi.deformation.set_first_order(r.params);
        poi.result.u0 = u0;
        poi.result.v0 = v0;
        poi.result.zncc = r.zncc;
        poi.result.iteration = r.iteration as f32;
        poi.result.convergence = r.convergence;
        poi.subset_radius = Point2D::new(rx as f32, ry as f32);
    }
    stages.push(StageReport::from_zncc(
        "icgn1-device",
        pois.iter().map(|p| p.result.zncc),
        threshold,
        elapsed,
    ));

    // The outlier filter is a post-process on the field, not a kernel, so it
    // runs on the host whatever produced the displacements. Leaving it out here
    // made the device path report one fewer stage than the CPU path for the same
    // plan -- which is not a cosmetic difference: the filter is what removes the
    // points whose correspondence locked onto the wrong speckle peak, and a
    // device run that skipped it would quietly report a field the CPU run
    // rejected.
    let measured_sigma = run_outliers(&mut pois, config, &mut stages);
    run_strain(&mut pois, config, threshold, measured_sigma, &mut stages);
    Ok(Dic2DReport { pois, stages })
}

/// Convenience wrapper that loads both images from disk.
///
/// Uses [`hicorr_io::image::load_image_2d`], which preserves the source's bit
/// depth; pass images you loaded yourself to [`correlate_2d`] if you need a
/// different scaling.
pub fn correlate_2d_files(
    reference: impl AsRef<std::path::Path>,
    target: impl AsRef<std::path::Path>,
    pois: Vec<Poi2D>,
    config: &Dic2DPlan,
) -> Result<Dic2DReport> {
    let reference = Arc::new(hicorr_io::image::load_image_2d(reference)?);
    let target = Arc::new(hicorr_io::image::load_image_2d(target)?);
    correlate_2d(reference, target, pois, config)
}

// ---------------------------------------------------------------------------
// 3D pipeline
// ---------------------------------------------------------------------------

/// Everything needed to run a volumetric (DVC) correlation.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Dvc3DPlan {
    /// Subset radii `(rx, ry, rz)` in voxels.
    pub subset_radius: (i32, i32, i32),
    /// Convergence criterion on the norm of the deformation increment.
    pub convergence: f32,
    /// Iteration cap per POI.
    pub max_iterations: usize,
    /// ZNCC at or above which a POI counts as valid in the report.
    ///
    /// As for [`Dic2DPlan::zncc_threshold`]: it never discards a displacement,
    /// but it does drive the `valid` column and the neighbour set of a strain
    /// fit, and it is meant to be read off the refined field.
    pub zncc_threshold: f32,
    /// Strain estimation, or `None` to skip that stage.
    ///
    /// Volumetric runs have no outlier stage yet: `reject_2d` is a test on a
    /// plane, and a 3D neighbourhood needs its own.
    pub strain: Option<StrainConfig>,
    /// Whether the correlation stages may use every core.
    ///
    /// See [`Dic2DPlan::parallel`]; the switch is the same one, and the
    /// volumetric plan carries its own copy because the three plans are
    /// independent values.
    pub parallel: bool,
}

impl Default for Dvc3DPlan {
    fn default() -> Self {
        Dvc3DPlan {
            subset_radius: (20, 20, 20),
            convergence: 1e-4,
            max_iterations: 30,
            zncc_threshold: 0.9,
            strain: None,
            parallel: true,
        }
    }
}

impl Dvc3DPlan {
    /// A configuration with the given subset radii.
    pub fn with_subset(rx: i32, ry: i32, rz: i32) -> Self {
        Dvc3DPlan {
            subset_radius: (rx, ry, rz),
            ..Default::default()
        }
    }

    /// Enable strain estimation.
    pub fn with_strain(mut self, subregion_radius: f32, neighbor_min: usize) -> Self {
        self.strain = Some(StrainConfig {
            subregion_radius,
            neighbor_min,
            ..Default::default()
        });
        self
    }

    /// The smallest distance from a volume face at which a POI can still be
    /// correlated, as `(margin_x, margin_y, margin_z)`.
    ///
    /// The 3D counterpart of [`Dic2DPlan::edge_margin`]; the rule is the same,
    /// `subset_radius + ceil(max_shift) + 2`, and the two extra voxels matter
    /// even more here because a volume is usually much smaller than an image.
    pub fn edge_margin(&self, max_shift: f32) -> (i32, i32, i32) {
        let slack = if max_shift.is_finite() && max_shift > 0.0 {
            max_shift.ceil() as i32
        } else {
            0
        };
        let border = hicorr_core::interp::DEFAULT_BORDER as i32;
        let (rx, ry, rz) = self.subset_radius;
        (
            rx + slack + border,
            ry + slack + border,
            rz + slack + border,
        )
    }

    /// The largest grid a volume of `dims` can hold, as inclusive bounds
    /// `(x0, x1, y0, y1, z0, z1)`; `None` when no position can hold a subset.
    ///
    /// The 3D counterpart of [`Dic2DPlan::auto_grid_bounds`], with the same
    /// rule: inset each axis by its own [`Self::edge_margin`] evaluated at that
    /// axis's radius, which is the largest shift the guess stage can produce.
    pub fn auto_grid_bounds(
        &self,
        dims: (usize, usize, usize),
    ) -> Option<(f32, f32, f32, f32, f32, f32)> {
        let (rx, ry, rz) = self.subset_radius;
        let (mx, _, _) = self.edge_margin(rx as f32);
        let (_, my, _) = self.edge_margin(ry as f32);
        let (_, _, mz) = self.edge_margin(rz as f32);
        let (dx, dy, dz) = (dims.0 as i32, dims.1 as i32, dims.2 as i32);
        let (x0, x1) = (mx, dx - 1 - mx);
        let (y0, y1) = (my, dy - 1 - my);
        let (z0, z1) = (mz, dz - 1 - mz);
        if x1 < x0 || y1 < y0 || z1 < z0 {
            return None;
        }
        Some((
            x0 as f32, x1 as f32, y0 as f32, y1 as f32, z0 as f32, z1 as f32,
        ))
    }

    /// Reject combinations that cannot work.
    pub fn validate(&self) -> Result<()> {
        let (rx, ry, rz) = self.subset_radius;
        if rx < 1 || ry < 1 || rz < 1 {
            return Err(CorrError::InvalidSubset3D { rx, ry, rz });
        }
        if self.convergence <= 0.0 || !self.convergence.is_finite() {
            return Err(CorrError::Other(format!(
                "convergence criterion must be finite and positive, got {}",
                self.convergence
            )));
        }
        if self.max_iterations == 0 {
            return Err(CorrError::Other("max_iterations must be at least 1".into()));
        }
        if let Some(s) = &self.strain {
            if !(s.subregion_radius.is_finite() && s.subregion_radius > 0.0) {
                return Err(CorrError::Other(format!(
                    "strain subregion_radius must be finite and positive, got {}",
                    s.subregion_radius
                )));
            }
            if s.neighbor_min < 4 {
                return Err(CorrError::Other(format!(
                    "strain neighbor_min must be at least 4 for a 3D fit, got {}",
                    s.neighbor_min
                )));
            }
        }
        Ok(())
    }
}

/// The result of a volumetric pipeline run.
#[derive(Debug, Clone, PartialEq)]
pub struct Dvc3DReport {
    /// The POIs, in the order they were supplied.
    pub pois: Vec<Poi3D>,
    /// One entry per stage that ran, in execution order.
    pub stages: Vec<StageReport>,
}

impl Dvc3DReport {
    /// The report for a named stage.
    pub fn stage(&self, name: &str) -> Option<&StageReport> {
        self.stages.iter().find(|s| s.stage == name)
    }

    /// Total wall-clock time across every stage.
    pub fn total_elapsed(&self) -> Duration {
        self.stages.iter().map(|s| s.elapsed).sum()
    }

    /// How many POIs ended up valid.
    pub fn valid_count(&self) -> usize {
        self.pois.iter().filter(|p| p.is_valid()).count()
    }
}

/// Run FFT-CC then IC-GN over a volume, optionally followed by strain.
///
/// The volumetric sequence is fixed -- there is no feature-guided or
/// Levenberg-Marquardt variant in the reference for 3D, so offering the choice
/// would be inventing API surface with nothing behind it.
pub fn correlate_3d(
    reference: Arc<Image3D>,
    target: Arc<Image3D>,
    mut pois: Vec<Poi3D>,
    config: &Dvc3DPlan,
) -> Result<Dvc3DReport> {
    config.validate()?;
    let mut stages = Vec::with_capacity(3);
    let threshold = config.zncc_threshold;
    let (rx, ry, rz) = config.subset_radius;

    {
        let mut fftcc = Fftcc3D::new(reference.clone(), target.clone(), rx, ry, rz)?;
        fftcc.prepare()?;
        let t0 = Instant::now();
        run_queue_3d(config.parallel, &mut pois, &fftcc);
        // See the 2D case: the FFT-CC peak is a circular-correlation value and
        // is not on the same scale as a refined ZNCC.
        stages.push(StageReport::from_zncc(
            "fftcc",
            pois.iter().map(|p| p.result.zncc),
            ZNCC_GUESS_THRESHOLD,
            t0.elapsed(),
        ));
    }

    {
        let mut d = Icgn3D1::new(
            reference,
            target,
            rx,
            ry,
            rz,
            config.convergence,
            config.max_iterations as i32,
        )?;
        d.prepare()?;
        let t0 = Instant::now();
        run_queue_3d(config.parallel, &mut pois, &d);
        stages.push(StageReport::from_zncc(
            "icgn3d1",
            pois.iter().map(|p| p.result.zncc),
            threshold,
            t0.elapsed(),
        ));
    }

    if let Some(s) = &config.strain {
        let mut strain = Strain::new(s.subregion_radius, s.neighbor_min);
        strain.set_description(s.description);
        strain.set_approximation(s.approximation);
        strain.set_zncc_threshold(threshold);
        strain.prepare_3d(&pois);
        let t0 = Instant::now();
        let fitted = strain.compute_3d(&mut pois);
        stages.push(StageReport::for_strain(pois.len(), fitted, t0.elapsed()));
    }

    Ok(Dvc3DReport { pois, stages })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hicorr_core::poi::{grid_poi_2d, ZNCC_OUT_OF_BOUNDS};
    use hicorr_dic::testutil::{speckle_seeded, translate_subpixel};

    /// A plan that survives a project file and comes back the same.
    #[cfg(feature = "serde")]
    fn round_trip<T>(value: &T)
    where
        T: serde::Serialize + for<'de> serde::Deserialize<'de> + PartialEq + core::fmt::Debug,
    {
        let json = serde_json::to_string_pretty(value).expect("serialise");
        let back: T = serde_json::from_str(&json).expect("deserialise");
        assert_eq!(
            &back, value,
            "a field did not survive the round trip:\n{json}"
        );
    }

    /// Strain settings that are not the defaults, for the round-trip tests.
    #[cfg(feature = "serde")]
    fn strain() -> StrainConfig {
        StrainConfig {
            subregion_radius: 37.5,
            neighbor_min: 7,
            description: StrainDescription::Eulerian,
            approximation: StrainApproximation::Green,
            mode: StrainMode::ShapeGradient,
            // The shape-gradient mode has no residual, so the test supplies
            // the noise level the pipeline would otherwise have measured.
            assumed_sigma_u: Some(0.005),
        }
    }

    /// Two mismatched keypoint lists, so a round trip that swapped them fails.
    #[cfg(feature = "serde")]
    fn keypoints() -> (Vec<Point2D>, Vec<Point2D>) {
        (
            vec![Point2D::new(1.5, 2.5), Point2D::new(-3.0, 4.25)],
            vec![Point2D::new(1.0, 2.0), Point2D::new(-3.5, 4.0)],
        )
    }

    /// A named parameter is written with the name it reports.
    ///
    /// Deliberately *not* "does it round-trip". A derive round-trips perfectly
    /// while spelling `LocalBspline` as `"LocalBspline"`, and that spelling would
    /// then disagree with the command line and with `StageReport`. It is the
    /// second spelling [`Interpolant::from_name`]'s documentation warns about,
    /// in the exact place it warns about it -- "a JSON config". So the assertion
    /// is on the string.
    #[cfg(feature = "serde")]
    #[test]
    fn a_named_parameter_is_written_with_the_name_it_reports() {
        for interpolant in Interpolant::ALL {
            let json = serde_json::to_string(&interpolant).expect("serialise");
            assert_eq!(json, format!("\"{}\"", interpolant.name()));
            assert_eq!(
                serde_json::from_str::<Interpolant>(&json).expect("deserialise"),
                interpolant
            );
        }
        for refinement in Refinement::ALL {
            let json = serde_json::to_string(&refinement).expect("serialise");
            assert_eq!(json, format!("\"{}\"", refinement.name()));
            assert_eq!(
                serde_json::from_str::<Refinement>(&json).expect("deserialise"),
                refinement
            );
        }
        for guess in InitialGuess::ALL {
            let json = serde_json::to_string(&guess).expect("serialise");
            assert_eq!(json, format!("\"{}\"", guess.name()));
            assert_eq!(
                serde_json::from_str::<InitialGuess>(&json).expect("deserialise"),
                guess
            );
        }
    }

    /// A misspelled name says what the valid ones are.
    ///
    /// The spelling is neither the Rust identifier nor its `snake_case` form, so
    /// someone hand-editing a project file cannot guess it from the type. The
    /// `snake_case` spelling is the one to test with, because it is the one a
    /// derive would have produced.
    #[cfg(feature = "serde")]
    #[test]
    fn a_misspelled_name_lists_the_valid_ones() {
        let error = serde_json::from_str::<Interpolant>("\"local_bspline\"").expect_err("rejected");
        let message = error.to_string();
        assert!(message.contains("local_bspline"), "{message}");
        assert!(message.contains("local-bspline"), "{message}");
    }

    /// Every field of the 2D and volumetric plans survives a project file.
    ///
    /// Each field is set to something that is *not* its default, so a field added
    /// without a matching serialisation cannot pass by looking like the default.
    #[cfg(feature = "serde")]
    #[test]
    fn every_field_of_every_plan_survives_a_round_trip() {
        let mut two_d = Dic2DPlan::with_subset(17, 23);
        two_d.initial_guess = InitialGuess::Feature;
        two_d.refinement = Refinement::Iclm2;
        two_d.interpolant = Interpolant::LocalBspline;
        two_d.convergence = 3.5e-5;
        two_d.max_iterations = 41;
        two_d.zncc_threshold = 0.83;
        two_d.strain = Some(strain());
        two_d.feature_keypoints = Some(keypoints());
        two_d.parallel = false;

        let mut volume = Dvc3DPlan::with_subset(9, 11, 13);
        volume.convergence = 6.25e-5;
        volume.max_iterations = 27;
        volume.zncc_threshold = 0.68;
        volume.strain = Some(strain());
        volume.parallel = false;

        round_trip(&two_d);
        round_trip(&volume);
    }

    /// The stereo plan survives a project file too.
    ///
    /// A separate function rather than a `#[cfg]`-guarded block inside the test
    /// above, for two reasons. The type lives in [`crate::stereo_pipeline`], so
    /// the name has to be *imported* under the feature, not merely mentioned
    /// under it -- and an import is a module-level item. And it shares the
    /// fixtures with the other two plans deliberately: a per-file copy of
    /// [`strain`] and [`keypoints`] is a per-file copy that can drift.
    #[cfg(all(feature = "serde", feature = "stereo"))]
    #[test]
    fn every_field_of_the_stereo_plan_survives_a_round_trip() {
        use crate::stereo_pipeline::Dic2DSPlan;

        let mut stereo = Dic2DSPlan::with_subset((11, 13), (29, 31));
        stereo.initial_guess = InitialGuess::None;
        stereo.refinement = Refinement::Nr1;
        stereo.stereo_refinement = Refinement::Iclm1;
        stereo.interpolant = Interpolant::LocalBspline;
        stereo.convergence = 2.5e-6;
        stereo.max_iterations = 12;
        stereo.stereo_convergence = 7.5e-4;
        stereo.stereo_max_iterations = 9;
        stereo.search = (77, 3);
        stereo.parallax = (-12.5, 4.25);
        stereo.zncc_threshold = 0.71;
        stereo.strain = Some(strain());
        stereo.feature_keypoints = Some(keypoints());
        stereo.parallel = false;

        round_trip(&stereo);
    }

    fn images(w: usize, h: usize, u: f32, v: f32) -> (Arc<Image2D>, Arc<Image2D>) {
        let r = Arc::new(speckle_seeded(w, h, 7));
        let t = Arc::new(translate_subpixel(&r, u, v).unwrap());
        (r, t)
    }

    /// The global path recovers a translation the same way the subset path does.
    ///
    /// The two methods share the guess stage and nothing else, so this is a test
    /// of the assembly between them: the nodal field is initialised from the
    /// POI guesses, the solve refines it, and the POIs read it back. A mistake
    /// anywhere in that chain shows up as a field that did not converge.
    #[test]
    fn the_global_path_recovers_a_translation() {
        let (u, v) = (2.4f32, -1.7f32);
        let (r, t) = images(160, 160, u, v);
        let pois = grid_poi_2d(40.0, 120.0, 20.0, 40.0, 120.0, 20.0);
        let report =
            correlate_2d_global(r, t, pois, 20.0, hicorr_global::GlobalPlan::default())
                .expect("a global solve");

        let names: Vec<&str> = report.stages.iter().map(|s| s.stage).collect();
        assert_eq!(names, vec!["fftcc", "global"]);
        assert_eq!(report.valid_count(), report.pois.len());

        let mut worst = 0.0f32;
        for p in &report.pois {
            worst = worst.max((p.deformation.u - u).abs());
            worst = worst.max((p.deformation.v - v).abs());
            assert!(
                p.strain.exx.abs() < 5e-4 && p.strain.eyy.abs() < 5e-4,
                "a translation has no strain: {:?}",
                p.strain
            );
        }
        assert!(worst < 0.01, "the global field is off by {worst} px");
    }

    /// An element size below a couple of pixels is refused, because a mesh
    /// finer than the speckle is a mesh that cannot be solved.
    #[test]
    fn the_global_path_refuses_a_degenerate_element() {
        let (r, t) = images(64, 64, 1.0, 0.0);
        let pois = grid_poi_2d(20.0, 44.0, 12.0, 20.0, 44.0, 12.0);
        let err = correlate_2d_global(r, t, pois, 1.0, hicorr_global::GlobalPlan::default())
            .expect_err("a one-pixel element");
        assert!(err.to_string().contains("at least 2 px"), "{err}");
    }

    /// Seed the integer part, as an FFT-CC pass would, so that a test without
    /// the FFT-CC stage still starts inside IC-GN's basin of convergence.
    fn seeded_pois(pois: &mut [Poi2D], u: f32, v: f32) {
        for p in pois.iter_mut() {
            p.deformation.u = u.round();
            p.deformation.v = v.round();
        }
    }

    /// Open a device series, or `None` on a machine without a device.
    ///
    /// This is now a one-liner because `CorrError` keeps "there is no device"
    /// matchable.  It used to open a throwaway `GpuPipeline2D` first, just to
    /// get at the device crate's own error type -- a workaround for the
    /// flattening that no longer exists.
    #[cfg(feature = "gpu")]
    fn device_series_or_skip() -> Option<DeviceSeries2D> {
        match DeviceSeries2D::open() {
            Ok(s) => Some(s),
            Err(e) if e.is_unavailable() => {
                eprintln!("skipping: {e}");
                None
            }
            Err(e) => panic!("opening the device failed: {e}"),
        }
    }

    #[test]
    fn the_full_sequence_runs_and_reports_every_stage() {
        let (u, v) = (2.4f32, -1.7f32);
        let (r, t) = images(160, 160, u, v);
        let pois = grid_poi_2d(40.0, 120.0, 20.0, 40.0, 120.0, 20.0);
        assert_eq!(pois.len(), 25);

        let config = Dic2DPlan::with_subset(20, 20).with_strain(40.0, 5);
        let result = correlate_2d(r, t, pois, &config).unwrap();

        let names: Vec<&str> = result.stages.iter().map(|s| s.stage).collect();
        assert_eq!(names, vec!["fftcc", "icgn1", "outliers", "strain"]);
        assert_eq!(result.pois.len(), 25);

        for p in &result.pois {
            assert!(p.result.zncc > 0.99, "zncc = {}", p.result.zncc);
            assert!(
                (p.deformation.u - u).abs() < 0.02,
                "u = {}",
                p.deformation.u
            );
            assert!(
                (p.deformation.v - v).abs() < 0.02,
                "v = {}",
                p.deformation.v
            );
        }

        let final_stage = result.stage("icgn1").unwrap();
        assert_eq!(final_stage.pois, 25);
        assert_eq!(final_stage.valid, 25);
        assert_eq!(final_stage.rejected, 0);
        assert!(final_stage.mean_zncc > 0.99);
        assert!(final_stage.valid_fraction() == 1.0);
        assert!(result.valid_count() == 25);
        assert!(result.total_elapsed() >= final_stage.elapsed);
    }

    #[test]
    fn refinement_none_keeps_the_integer_guess() {
        let (r, t) = images(160, 160, 3.0, -2.0);
        let mut pois = grid_poi_2d(40.0, 120.0, 20.0, 40.0, 120.0, 20.0);
        seeded_pois(&mut pois, 3.0, -2.0);

        // `strain: None` because this test is about which *correlation* stages
        // run. Strain is a separate stage with its own switch, and leaving it
        // on would make the assertion below about a stage the test never asked
        // for.
        let config = Dic2DPlan {
            initial_guess: InitialGuess::None,
            refinement: Refinement::None,
            strain: None,
            outliers: None,
            ..Dic2DPlan::with_subset(20, 20)
        };
        let result = correlate_2d(r, t, pois.clone(), &config).unwrap();
        // No stage ran at all, and the POIs are untouched.
        assert!(result.stages.is_empty());
        assert_eq!(result.pois, pois);
    }

    /// The serial replay switch must not change an answer.
    ///
    /// This is the whole contract of [`Dic2DPlan::parallel`]: D-050 tab 6 lets
    /// the user turn the parallel POI loop off so that a run can be replayed one
    /// POI at a time, and a debugging aid that changes the number it is being
    /// used to debug is worse than no aid at all.
    ///
    /// Compared field by field rather than on ZNCC alone, because the claim is
    /// about the *report* -- the same stages, the same counts, the same
    /// displacements -- and not merely about the score.
    #[test]
    fn turning_off_the_parallel_poi_loop_changes_nothing() {
        let (u, v) = (2.4f32, -1.7f32);
        let (r, t) = images(200, 200, u, v);
        let pois = grid_poi_2d(48.0, 152.0, 16.0, 48.0, 152.0, 16.0);
        assert!(
            pois.len() > 20,
            "the grid is too small to be worth splitting"
        );

        let mut parallel = Dic2DPlan::with_subset(20, 20).with_strain(40.0, 5);
        parallel.parallel = true;
        let mut serial = parallel.clone();
        serial.parallel = false;

        let a = correlate_2d(r.clone(), t.clone(), pois.clone(), &parallel).unwrap();
        let b = correlate_2d(r, t, pois, &serial).unwrap();

        assert_eq!(a.stages.len(), b.stages.len());
        for (x, y) in a.stages.iter().zip(&b.stages) {
            assert_eq!(x.stage, y.stage);
            assert_eq!(x.pois, y.pois);
            assert_eq!(x.valid, y.valid);
            assert_eq!(x.rejected, y.rejected);
            // Bit-exact, not approximate: the two paths run the same arithmetic
            // in the same order per POI, so a difference here means a POI was
            // given the wrong workspace rather than that summation order moved.
            assert_eq!(x.mean_zncc, y.mean_zncc, "{} disagrees", x.stage);
            assert_eq!(x.min_zncc, y.min_zncc, "{} disagrees", x.stage);
        }

        assert_eq!(a.pois.len(), b.pois.len());
        for (x, y) in a.pois.iter().zip(&b.pois) {
            assert_eq!(x.location, y.location);
            assert_eq!(x.deformation, y.deformation);
            assert_eq!(x.result, y.result);
        }
    }

    /// Every refinement must reach the same answer on a pure translation.
    #[test]
    fn every_refinement_recovers_a_subpixel_shift() {
        let (u, v) = (2.4f32, -1.7f32);
        for refinement in [
            Refinement::Icgn1,
            Refinement::Icgn2,
            Refinement::Iclm1,
            Refinement::Iclm2,
            Refinement::Nr1,
        ] {
            let (r, t) = images(160, 160, u, v);
            let mut pois = grid_poi_2d(40.0, 120.0, 40.0, 40.0, 120.0, 40.0);
            seeded_pois(&mut pois, u, v);
            let config = Dic2DPlan {
                initial_guess: InitialGuess::None,
                refinement,
                // The strain stage is not what this test is measuring.
                strain: None,
                outliers: None,
                ..Dic2DPlan::with_subset(20, 20)
            };
            let result = correlate_2d(r, t, pois, &config).unwrap();
            assert_eq!(result.stages.len(), 1);
            assert_eq!(result.stages[0].stage, refinement.name());
            for p in &result.pois {
                assert!(
                    p.result.zncc > 0.99,
                    "{refinement:?}: zncc = {} at ({}, {})",
                    p.result.zncc,
                    p.location.x,
                    p.location.y
                );
                assert!(
                    (p.deformation.u - u).abs() < 0.02,
                    "{refinement:?}: u = {}",
                    p.deformation.u
                );
                assert!(
                    (p.deformation.v - v).abs() < 0.02,
                    "{refinement:?}: v = {}",
                    p.deformation.v
                );
            }
        }
    }

    #[test]
    fn the_feature_path_needs_keypoints() {
        let (r, t) = images(160, 160, 2.0, 1.0);
        let config = Dic2DPlan {
            initial_guess: InitialGuess::Feature,
            outliers: None,
            ..Dic2DPlan::with_subset(20, 20)
        };
        let err = correlate_2d(r, t, vec![], &config).unwrap_err().to_string();
        assert!(err.contains("no feature_keypoints"), "{err}");
    }

    #[test]
    fn mismatched_keypoint_counts_are_rejected_up_front() {
        let config = Dic2DPlan::with_subset(20, 20)
            .with_feature_keypoints(vec![Point2D::new(0.0, 0.0)], vec![]);
        let err = config.validate().unwrap_err().to_string();
        assert!(err.contains("1 reference keypoints but 0"), "{err}");
    }

    #[test]
    fn the_local_interpolant_is_offered_only_for_the_two_schemes_it_was_written_for() {
        // The rule is a pair -- interpolant and refinement -- so it has no home
        // in either enum alone. It is public because the dialog that offers both
        // has to state it; a form that lets the user pick a combination the run
        // then refuses has wasted the run.
        let supported: Vec<&str> = Refinement::ALL
            .iter()
            .filter(|r| Interpolant::LocalBspline.supports(**r))
            .map(|r| r.name())
            .collect();
        assert_eq!(supported, vec!["icgn1", "iclm1"]);

        for refinement in Refinement::ALL {
            assert!(
                Interpolant::Bspline.supports(refinement),
                "the exact B-spline works with every refinement, including {}",
                refinement.name()
            );
        }
    }

    #[test]
    fn the_refusal_names_every_scheme_that_would_have_worked() {
        // The message and the rule come from the same predicate, so a change to
        // one cannot leave the other listing a scheme that no longer works.
        //
        // Matched rather than `expect_err` because the success type is a
        // `Box<dyn Interpolation2D>`, which is not `Debug`.
        let target = Arc::new(Image2D::new(64, 64));
        let err = match target_interpolant(Interpolant::LocalBspline, &target, Refinement::Icgn2) {
            Ok(_) => panic!("icgn2 cannot use the local interpolant"),
            Err(error) => error.to_string(),
        };
        assert!(err.contains("icgn1 and iclm1"), "{err}");
        assert!(
            err.contains("icgn2"),
            "the message must name what was asked for: {err}"
        );
    }

    #[test]
    fn a_default_plan_has_no_device_conflict() {
        // The baseline the other three are differences from.
        assert_eq!(Dic2DPlan::with_subset(20, 20).device_conflict(), None);
    }

    #[test]
    fn each_device_conflict_is_the_rule_the_device_path_enforces() {
        let icgn2 = Dic2DPlan {
            refinement: Refinement::Icgn2,
            outliers: None,
            ..Dic2DPlan::with_subset(20, 20)
        };
        assert_eq!(icgn2.device_conflict(), Some(DeviceConflict::Refinement));
        assert!(DeviceConflict::Refinement.message(&icgn2).contains("icgn2"));

        // Not a limitation of the kernels -- they take `rx` and `ry`
        // separately -- but of the batch, which derives every sample from one
        // `nx`.
        let oblong = Dic2DPlan::with_subset(20, 24);
        assert_eq!(
            oblong.device_conflict(),
            Some(DeviceConflict::NonSquareSubset)
        );
        assert!(DeviceConflict::NonSquareSubset
            .message(&oblong)
            .contains("square"));

        let local = Dic2DPlan {
            interpolant: Interpolant::LocalBspline,
            outliers: None,
            ..Dic2DPlan::with_subset(20, 20)
        };
        assert_eq!(local.device_conflict(), Some(DeviceConflict::Interpolant));
        assert!(DeviceConflict::Interpolant
            .message(&local)
            .contains("local-bspline"));
    }

    #[test]
    fn the_device_conflict_reported_first_is_the_one_the_run_would_hit() {
        // A plan that breaks all three rules reports the refinement, because
        // that is the order `check_device_plan` checks in. A dialog showing one
        // conflict at a time must show the same one.
        let broken = Dic2DPlan {
            refinement: Refinement::Iclm2,
            interpolant: Interpolant::LocalBspline,
            outliers: None,
            ..Dic2DPlan::with_subset(11, 13)
        };
        assert_eq!(broken.device_conflict(), Some(DeviceConflict::Refinement));
    }

    #[test]
    fn the_device_conflict_is_available_without_the_gpu_feature() {
        // It is a statement about the plan, not about whether this build can
        // execute one: the plan goes into a project file that a build with the
        // device path may open, and the dialog has to state the rules whichever
        // build it is in. Nothing here is behind `cfg(feature = "gpu")` -- if
        // that ever changes, this test stops compiling, which is the point.
        let plan = Dic2DPlan::with_subset(20, 20);
        assert_eq!(plan.device_conflict(), None);
    }

    #[test]
    fn the_feature_path_runs_and_gets_the_right_answer() {
        let (u, v) = (2.4f32, -1.7f32);
        let (r, t) = images(200, 200, u, v);
        // A keypoint every 10 px, all obeying the same rigid shift.  The
        // spacing matters: `FeatureAffine2D` needs at least
        // `RansacConfig::sample_number` (3) keypoints within `search_radius`
        // (which defaults to `sqrt(rx^2 + ry^2)` = 28.3 here) of *every* POI,
        // and when it finds none it does not fall back to k-NN -- it returns
        // `ZNCC_FEATURE_INSUFFICIENT` (-1).  A sparse grid leaves the outer
        // POIs with an empty neighbourhood.
        let mut kp_ref = Vec::new();
        let mut kp_tar = Vec::new();
        for j in 0..19 {
            for i in 0..19 {
                let (x, y) = (10.0 + i as f32 * 10.0, 10.0 + j as f32 * 10.0);
                kp_ref.push(Point2D::new(x, y));
                kp_tar.push(Point2D::new(x + u, y + v));
            }
        }

        let config = Dic2DPlan {
            // Only the guess and the refinement are being named below.
            strain: None,
            outliers: None,
            ..Dic2DPlan::with_subset(20, 20)
        }
        .with_feature_keypoints(kp_ref, kp_tar);
        // Supplying keypoints selects the feature guess, which *replaces* the
        // FFT-CC stage rather than following it.
        assert_eq!(config.initial_guess, InitialGuess::Feature);

        let (mx, my) = config.edge_margin(3.0);
        let pois = grid_poi_2d(
            mx as f32,
            (200 - 1 - mx) as f32,
            20.0,
            my as f32,
            (200 - 1 - my) as f32,
            20.0,
        );
        let result = correlate_2d(r, t, pois, &config).unwrap();

        let names: Vec<&str> = result.stages.iter().map(|s| s.stage).collect();
        assert_eq!(names, vec!["feature", "icgn1"]);

        // The feature stage has no ZNCC to report, so it reports its consensus
        // set instead.  Scoring it as a correlation would give `valid: 0`.
        let feature = result.stage("feature").unwrap();
        assert_eq!(feature.rejected, 0);
        assert_eq!(feature.valid, feature.pois);
        assert_eq!(feature.mean_zncc, 0.0);
        assert!(feature.mean_features > 3.0, "{}", feature.mean_features);

        for p in &result.pois {
            assert!(p.result.zncc > 0.99, "zncc = {}", p.result.zncc);
            assert!(
                (p.deformation.u - u).abs() < 0.02,
                "u = {}",
                p.deformation.u
            );
            assert!(
                (p.deformation.v - v).abs() < 0.02,
                "v = {}",
                p.deformation.v
            );
        }
    }

    /// A POI with no keypoints in range must be reported, not ignored.
    #[test]
    fn a_feature_run_with_no_keypoints_in_range_is_all_rejected() {
        let (r, t) = images(200, 200, 2.0, 1.0);
        // All keypoints crammed into one corner, far from the POIs.
        let kp_ref = vec![
            Point2D::new(5.0, 5.0),
            Point2D::new(8.0, 5.0),
            Point2D::new(5.0, 8.0),
        ];
        let kp_tar: Vec<Point2D> = kp_ref
            .iter()
            .map(|p| Point2D::new(p.x + 2.0, p.y + 1.0))
            .collect();
        let config = Dic2DPlan::with_subset(20, 20).with_feature_keypoints(kp_ref, kp_tar);

        let pois = grid_poi_2d(100.0, 160.0, 20.0, 100.0, 160.0, 20.0);
        let result = correlate_2d(r, t, pois, &config).unwrap();
        let feature = result.stage("feature").unwrap();
        assert_eq!(feature.valid, 0);
        assert_eq!(feature.rejected, feature.pois);
        assert_eq!(feature.mean_features, 0.0);
        for p in &result.pois {
            assert_eq!(p.result.zncc, hicorr_core::poi::ZNCC_FEATURE_INSUFFICIENT);
        }
    }

    #[test]
    fn a_bad_subset_radius_is_rejected() {
        let (r, t) = images(64, 64, 1.0, 1.0);
        for bad in [(0, 20), (20, 0), (-1, 20)] {
            let config = Dic2DPlan::with_subset(bad.0, bad.1);
            let err = correlate_2d(r.clone(), t.clone(), vec![], &config)
                .unwrap_err()
                .to_string();
            assert!(err.contains("subset radius"), "{bad:?}: {err}");
        }
    }

    #[test]
    fn a_bad_convergence_or_iteration_count_is_rejected() {
        let (r, t) = images(64, 64, 1.0, 1.0);
        for c in [
            Dic2DPlan {
                convergence: 0.0,
                outliers: None,
                ..Dic2DPlan::with_subset(20, 20)
            },
            Dic2DPlan {
                convergence: -1.0,
                outliers: None,
                ..Dic2DPlan::with_subset(20, 20)
            },
            Dic2DPlan {
                max_iterations: 0,
                outliers: None,
                ..Dic2DPlan::with_subset(20, 20)
            },
        ] {
            assert!(correlate_2d(r.clone(), t.clone(), vec![], &c).is_err());
        }
    }

    #[test]
    fn a_bad_strain_config_is_rejected() {
        let (r, t) = images(64, 64, 1.0, 1.0);
        let bad_radius = Dic2DPlan::with_subset(20, 20).with_strain(0.0, 5);
        assert!(correlate_2d(r.clone(), t.clone(), vec![], &bad_radius).is_err());

        let bad_neighbors = Dic2DPlan::with_subset(20, 20).with_strain(40.0, 2);
        assert!(correlate_2d(r, t, vec![], &bad_neighbors).is_err());
    }

    /// Out-of-bounds POIs must be reported as *rejected*, not silently counted
    /// as valid -- that distinction is the whole point of the report.
    #[test]
    fn out_of_bounds_pois_are_counted_as_rejected() {
        let (r, t) = images(120, 120, 1.5, 1.5);
        // One POI in the middle, one jammed against the border.
        let pois = vec![Poi2D::new(60.0, 60.0), Poi2D::new(2.0, 2.0)];
        let config = Dic2DPlan {
            refinement: Refinement::None,
            outliers: None,
            ..Dic2DPlan::with_subset(20, 20)
        };
        let result = correlate_2d(r, t, pois, &config).unwrap();
        let report = result.stage("fftcc").unwrap();
        assert_eq!(report.pois, 2);
        // The FFT-CC stage scores against a threshold of zero, not against
        // `config.zncc_threshold`: the only distinction it can draw is
        // "produced a number" versus "returned a sentinel". See
        // `ZNCC_GUESS_THRESHOLD`.
        assert_eq!(report.valid, 1);
        assert_eq!(report.rejected, 1);
        assert_eq!(report.valid_fraction(), 0.5);
        // The mean is taken over the non-rejected POIs only.
        assert!(
            (0.0..=1.0).contains(&report.mean_zncc),
            "mean = {}",
            report.mean_zncc
        );
    }

    #[test]
    fn an_empty_poi_list_is_not_an_error() {
        let (r, t) = images(64, 64, 1.0, 1.0);
        let config = Dic2DPlan {
            // An empty POI list still runs the guess and the refinement, which
            // is what the two stages below are. Strain is off so that the count
            // is about those two and not about the default plan.
            strain: None,
            outliers: None,
            ..Dic2DPlan::with_subset(20, 20)
        };
        let result = correlate_2d(r, t, vec![], &config).unwrap();
        assert!(result.pois.is_empty());
        assert_eq!(result.stages.len(), 2);
        for s in &result.stages {
            assert_eq!(s.pois, 0);
            assert_eq!(s.valid, 0);
            assert_eq!(s.mean_zncc, 0.0);
            assert_eq!(s.valid_fraction(), 0.0);
        }
        assert_eq!(result.valid_count(), 0);
    }

    #[test]
    fn stage_report_stats_ignore_sentinels() {
        // Two good values, one sentinel.
        let report = StageReport::from_zncc(
            "x",
            [0.95f32, 0.85, -3.0].into_iter(),
            0.9,
            Duration::from_millis(1),
        );
        assert_eq!(report.pois, 3);
        assert_eq!(report.valid, 1);
        assert_eq!(report.rejected, 1);
        // The sentinel must not drag the statistics down.
        assert!(
            (report.mean_zncc - 0.9).abs() < 1e-6,
            "{}",
            report.mean_zncc
        );
        assert!((report.min_zncc - 0.85).abs() < 1e-6);
        assert!((report.max_zncc - 0.95).abs() < 1e-6);
    }

    #[test]
    fn a_report_with_every_poi_rejected_is_all_zeroes() {
        let report = StageReport::from_zncc("x", [-3.0f32, -4.0].into_iter(), 0.9, Duration::ZERO);
        assert_eq!(report.rejected, 2);
        assert_eq!(report.valid, 0);
        assert_eq!(report.mean_zncc, 0.0);
        assert_eq!(report.min_zncc, 0.0);
        assert_eq!(report.max_zncc, 0.0);
    }

    #[test]
    fn the_three_d_config_validates_its_own_shape() {
        assert!(Dvc3DPlan::with_subset(0, 20, 20).validate().is_err());
        assert!(Dvc3DPlan::with_subset(20, 20, -1).validate().is_err());
        assert!(Dvc3DPlan::with_subset(20, 20, 20).validate().is_ok());
        // 3D needs four neighbours for a plane, not three.
        assert!(Dvc3DPlan::with_subset(20, 20, 20)
            .with_strain(40.0, 3)
            .validate()
            .is_err());
        assert!(Dvc3DPlan::with_subset(20, 20, 20)
            .with_strain(40.0, 4)
            .validate()
            .is_ok());
    }

    #[test]
    fn a_three_d_run_reports_both_stages() {
        use hicorr_core::poi::grid_poi_3d;
        use hicorr_dic::testutil::{speckle_3d, translate_subpixel_3d};

        let (u, v, w) = (2.0f32, -1.0f32, 1.0f32);
        let r = Arc::new(speckle_3d(60, 60, 60));
        let t = Arc::new(translate_subpixel_3d(&r, u, v, w).unwrap());
        let (dx, dy, dz) = r.dims();
        let (dx, dy, dz) = (dx as i32, dy as i32, dz as i32);

        let config = Dvc3DPlan::with_subset(16, 16, 16);
        // 16 (radius) + 2 (expected shift) + 2 (B-spline border) = 20.
        let (mx, my, mz) = config.edge_margin(2.0);
        assert_eq!((mx, my, mz), (20, 20, 20));

        // A grid spanning exactly the legal band: 20 ..= 39 on each axis.
        let mut pois = grid_poi_3d(
            mx as f32,
            (dx - 1 - mx) as f32,
            (dx - 1 - 2 * mx) as f32,
            my as f32,
            (dy - 1 - my) as f32,
            (dy - 1 - 2 * my) as f32,
            mz as f32,
            (dz - 1 - mz) as f32,
            (dz - 1 - 2 * mz) as f32,
        );
        assert_eq!(pois.len(), 8);
        for p in pois.iter_mut() {
            p.deformation.u = u;
            p.deformation.v = v;
            p.deformation.w = w;
        }

        let result = correlate_3d(r, t, pois, &config).unwrap();
        let names: Vec<&str> = result.stages.iter().map(|s| s.stage).collect();
        assert_eq!(names, vec!["fftcc", "icgn3d1"]);
        for p in &result.pois {
            assert!(
                p.result.zncc > 0.99,
                "zncc = {} at ({}, {}, {})",
                p.result.zncc,
                p.location.x,
                p.location.y,
                p.location.z
            );
            assert!(
                (p.deformation.u - u).abs() < 0.05,
                "u = {}",
                p.deformation.u
            );
            assert!(
                (p.deformation.w - w).abs() < 0.05,
                "w = {}",
                p.deformation.w
            );
        }
    }

    /// The margin rule is the difference between "3% of my POIs came back at
    /// `ZNCC = -3`" and a run that works.  Pin it.
    ///
    /// This test is about the *refinement* stage, not FFT-CC: FFT-CC only
    /// copies an integer window and needs `radius + |shift|` of margin, while
    /// the interpolators need `radius + |shift| + 2`.  A POI can therefore pass
    /// FFT-CC and fail IC-GN, which is exactly the confusing case.
    #[test]
    fn the_edge_margin_keeps_pois_inside_the_interpolable_region() {
        // Identical images, so the only thing that can put a POI out of range
        // is the interpolator's border band.
        let r = Arc::new(speckle_seeded(120, 120, 11));
        let t = r.clone();
        let plan = Dic2DPlan {
            initial_guess: InitialGuess::None,
            outliers: None,
            ..Dic2DPlan::with_subset(20, 20)
        };
        let (mx, my) = plan.edge_margin(0.0);
        assert_eq!((mx, my), (22, 22));

        // Exactly on the margin, the warped subset is interpolable everywhere.
        let pois = vec![
            Poi2D::new(mx as f32, my as f32),
            Poi2D::new((120 - 1 - mx) as f32, (120 - 1 - my) as f32),
        ];
        let result = correlate_2d(r.clone(), t.clone(), pois, &plan).unwrap();
        let report = result.stage("icgn1").unwrap();
        assert_eq!(report.rejected, 0, "margin POIs must all correlate");
        assert_eq!(report.valid, 2);

        // One pixel closer to the edge and the target sampling reaches into the
        // band the cubic B-spline refuses.
        let pois = vec![Poi2D::new((mx - 1) as f32, (my - 1) as f32)];
        let result = correlate_2d(r, t, pois, &plan).unwrap();
        assert_eq!(result.stage("icgn1").unwrap().rejected, 1);
        assert_eq!(result.pois[0].result.zncc, ZNCC_OUT_OF_BOUNDS);
    }

    /// A masked subset is a first-order-only feature, and saying so is part of
    /// the contract.
    ///
    /// The other six schemes correlate a square. A plan that asked for a disc
    /// and silently got a square would produce a strain field that differs from
    /// the same project run with `icgn1`, and nothing in the output would say
    /// why.
    #[test]
    fn a_masked_subset_needs_the_scheme_that_implements_it() {
        let mut plan = Dic2DPlan::with_subset(16, 16);
        plan.subset_shape = SubsetShape::Circle;

        plan.refinement = Refinement::Icgn1;
        plan.validate().expect("icgn1 accepts a disc");

        for kind in [
            Refinement::Icgn2,
            Refinement::Iclm1,
            Refinement::Iclm2,
            Refinement::Nr1,
            Refinement::Rgdic1,
        ] {
            plan.refinement = kind;
            let err = plan.validate().expect_err("only icgn1 implements a disc");
            let msg = err.to_string();
            assert!(
                msg.contains("circle") && msg.contains(kind.name()),
                "{kind:?} produced {msg}"
            );
        }
    }

    /// The device path refuses a masked subset rather than correlating a square.
    #[test]
    fn the_device_refuses_a_masked_subset() {
        let mut plan = Dic2DPlan::with_subset(16, 16);
        assert!(plan.device_conflict().is_none(), "a rect subset is fine");

        plan.subset_shape = SubsetShape::Circle;
        assert_eq!(plan.device_conflict(), Some(DeviceConflict::SubsetShape));
        let msg = DeviceConflict::SubsetShape.message(&plan);
        assert!(msg.contains("circle"), "{msg}");
    }

    /// The outlier stage sits between the refinement and the strain fit.
    #[test]
    fn the_outlier_stage_runs_between_refinement_and_strain() {
        let (r, t) = images(96, 96, 1.0, 1.0);
        let pois = grid_poi_2d(30.0, 70.0, 8.0, 30.0, 70.0, 8.0);
        let plan = Dic2DPlan {
            outliers: Some(OutlierConfig::with_radius(20.0)),
            strain: Some(StrainConfig {
                subregion_radius: 20.0,
                neighbor_min: 4,
                ..StrainConfig::default()
            }),
            ..Dic2DPlan::with_subset(16, 16)
        };
        let result = correlate_2d(r, t, pois, &plan).expect("a rigid translation");
        let names: Vec<&str> = result.stages.iter().map(|s| s.stage).collect();
        assert_eq!(
            names,
            vec!["fftcc", "icgn1", "outliers", "strain"],
            "{names:?}"
        );
    }

    #[test]
    fn the_edge_margin_rounds_up_and_reserves_the_border() {
        let plan = Dic2DPlan::with_subset(20, 15);
        assert_eq!(plan.edge_margin(0.0), (22, 17));
        assert_eq!(plan.edge_margin(-5.0), (22, 17));
        assert_eq!(plan.edge_margin(f32::NAN), (22, 17));
        // A fractional shift rounds up, never down.
        assert_eq!(plan.edge_margin(0.1), (23, 18));
        assert_eq!(plan.edge_margin(2.0), (24, 19));

        let plan = Dvc3DPlan::with_subset(10, 11, 12);
        assert_eq!(plan.edge_margin(0.0), (12, 13, 14));
        assert_eq!(plan.edge_margin(3.0), (15, 16, 17));
    }

    /// The device path must reproduce the CPU path through the *whole*
    /// pipeline, not just through the refinement stage.
    ///
    /// That distinction matters because the two entry points share the guess and
    /// the strain stages by construction, and the only way to check the sharing
    /// actually happened is to run both and compare everything a caller reads:
    /// the displacements, the ZNCCs, the stage names and the per-stage counts.
    ///
    /// A machine without a device skips rather than fails.
    #[cfg(feature = "gpu")]
    #[test]
    fn the_device_pipeline_matches_the_cpu_one() {
        use hicorr_gpu::GpuPipeline2D;

        let mut device = match GpuPipeline2D::new() {
            Ok(d) => d,
            Err(e) if e.is_unavailable() => {
                eprintln!("skipping: {e}");
                return;
            }
            Err(e) => panic!("opening the device failed: {e}"),
        };

        // A sub-pixel shift and a slight shear, so IC-GN has real work to do
        // and the two engines cannot agree by accident.
        let (u, v) = (2.35f32, -1.72f32);
        let (r, t) = images(256, 256, u, v);
        let pois = grid_poi_2d(48.0, 208.0, 16.0, 48.0, 208.0, 16.0);
        assert!(pois.len() > 90, "only {} POIs", pois.len());

        let plan = Dic2DPlan::with_subset(20, 20).with_strain(60.0, 5);
        let cpu = correlate_2d(Arc::clone(&r), Arc::clone(&t), pois.clone(), &plan).unwrap();
        let gpu = correlate_2d_on_device(r, t, pois, &plan, &mut device).unwrap();

        assert_eq!(gpu.pois.len(), cpu.pois.len());
        assert_eq!(gpu.stages.len(), cpu.stages.len());

        let mut worst_uv = 0.0f32;
        let mut worst_zncc = 0.0f32;
        for (a, b) in cpu.pois.iter().zip(&gpu.pois) {
            assert!(
                a.result.zncc > 0.0 && b.result.zncc > 0.0,
                "one side rejected a POI the other accepted: {} vs {} at ({}, {})",
                a.result.zncc,
                b.result.zncc,
                a.location.x,
                a.location.y
            );
            worst_uv = worst_uv.max(
                ((a.deformation.u - b.deformation.u).powi(2)
                    + (a.deformation.v - b.deformation.v).powi(2))
                .sqrt(),
            );
            worst_zncc = worst_zncc.max((a.result.zncc - b.result.zncc).abs());
            // The strain stage reads the refined field, so it only agrees if the
            // refinement did.
            for (x, y) in [
                (a.strain.exx, b.strain.exx),
                (a.strain.eyy, b.strain.eyy),
                (a.strain.exy, b.strain.exy),
            ] {
                assert!(
                    (x - y).abs() < 1e-3,
                    "strain differs: {x} vs {y} at ({}, {})",
                    a.location.x,
                    a.location.y
                );
            }
        }
        assert!(
            worst_uv < 0.01,
            "worst displacement disagreement {worst_uv} px"
        );
        assert!(worst_zncc < 1e-3, "worst ZNCC disagreement {worst_zncc}");
        eprintln!(
            "{} POIs: worst |du,dv| {worst_uv:.6} px, worst |dZNCC| {worst_zncc:.6}",
            cpu.pois.len()
        );

        // The stage list has to match, including which stage ran on which
        // engine, because that is what a caller reads to decide whether the
        // device was actually used.
        let cpu_names: Vec<&str> = cpu.stages.iter().map(|s| s.stage).collect();
        let gpu_names: Vec<&str> = gpu.stages.iter().map(|s| s.stage).collect();
        // The two correlation stages name their engine; everything after the
        // refinement runs on the host in both cases, so the outlier filter and
        // the strain fit appear with the same names on both sides.
        assert_eq!(
            cpu_names,
            vec!["fftcc", "icgn1", "outliers", "strain"],
            "the CPU stage table changed"
        );
        assert_eq!(
            gpu_names,
            vec!["fftcc-device", "icgn1-device", "outliers", "strain"],
            "the device stage table changed"
        );
        for (a, b) in cpu.stages.iter().zip(&gpu.stages) {
            assert_eq!(a.pois, b.pois, "stage {} counted different POIs", a.stage);
            assert_eq!(
                a.valid, b.valid,
                "stage {} counted different valid",
                a.stage
            );
        }

        // And the answer has to be the one that was applied.
        let mean_u = gpu.pois.iter().map(|p| p.deformation.u).sum::<f32>() / gpu.pois.len() as f32;
        let mean_v = gpu.pois.iter().map(|p| p.deformation.v).sum::<f32>() / gpu.pois.len() as f32;
        assert!((mean_u - u).abs() < 0.05, "mean u {mean_u}, applied {u}");
        assert!((mean_v - v).abs() < 0.05, "mean v {mean_v}, applied {v}");
    }

    /// A plan the device cannot serve must be refused with an error, not
    /// quietly served by the CPU.
    #[cfg(feature = "gpu")]
    #[test]
    fn the_device_path_refuses_a_plan_it_cannot_run() {
        use hicorr_gpu::GpuPipeline2D;

        let mut device = match GpuPipeline2D::new() {
            Ok(d) => d,
            Err(e) if e.is_unavailable() => {
                eprintln!("skipping: {e}");
                return;
            }
            Err(e) => panic!("opening the device failed: {e}"),
        };
        let (r, t) = images(128, 128, 1.0, 0.0);
        let pois = grid_poi_2d(40.0, 88.0, 16.0, 40.0, 88.0, 16.0);

        // IC-GN 2nd-order is a real CPU scheme with no device kernel.
        let plan = Dic2DPlan {
            refinement: Refinement::Icgn2,
            outliers: None,
            ..Dic2DPlan::with_subset(20, 20)
        };
        let err = correlate_2d_on_device(r, t, pois, &plan, &mut device).unwrap_err();
        assert!(
            err.to_string().contains("icgn2"),
            "the error should name the scheme it refused: {err}"
        );

        // And a non-square subset, which one launch cannot express.
        let (r, t) = images(128, 128, 1.0, 0.0);
        let pois = grid_poi_2d(40.0, 88.0, 16.0, 40.0, 88.0, 16.0);
        let plan = Dic2DPlan::with_subset(20, 12);
        let err = correlate_2d_on_device(r, t, pois, &plan, &mut device).unwrap_err();
        assert!(
            err.to_string().contains("square"),
            "the error should say what shape it needs: {err}"
        );
    }

    /// The series entry point must upload the reference once and then agree
    /// with the pair entry point on every frame.
    ///
    /// # Why both halves are asserted
    ///
    /// The agreement half is the correctness half: a series that reused a
    /// reference-side plane it should have replaced, or that left a stale
    /// `tar_dims` behind, produces a *plausible* field rather than an error, so
    /// only a comparison against the pair path can see it.  It is checked on
    /// every frame, not just the first, because the first frame cannot be wrong
    /// in the way a series is wrong -- the bug is always in the second upload.
    ///
    /// The upload-count half is the part a timing cannot check.  A series that
    /// sends the reference every frame is correct and slow, which is exactly the
    /// state this entry point exists to leave; on a fast machine the two look
    /// alike in a stopwatch and only the counter tells them apart.
    #[cfg(feature = "gpu")]
    #[test]
    fn the_device_series_uploads_the_reference_once_and_agrees_frame_by_frame() {
        use hicorr_gpu::GpuPipeline2D;

        // This device serves two purposes: it is the availability probe for the
        // whole test, and it is the pair path the series is compared against.
        let mut pair_device = match GpuPipeline2D::new() {
            Ok(d) => d,
            Err(e) if e.is_unavailable() => {
                eprintln!("skipping: {e}");
                return;
            }
            Err(e) => panic!("opening the device failed: {e}"),
        };
        pair_device.warm_up().unwrap();

        let (w, h) = (256usize, 256usize);
        let reference = Arc::new(speckle_seeded(w, h, 7));
        // Three different shifts, each inside the subset radius so FFT-CC can
        // find them without a pyramid, and none of them equal to another.
        let shifts = [(2.35f32, -1.72f32), (-3.10f32, 4.05f32), (0.80f32, 0.60f32)];
        let targets: Vec<Arc<Image2D>> = shifts
            .iter()
            .map(|&(u, v)| Arc::new(translate_subpixel(&reference, u, v).unwrap()))
            .collect();

        let pois = grid_poi_2d(48.0, 208.0, 16.0, 48.0, 208.0, 16.0);
        assert!(pois.len() > 90, "only {} POIs", pois.len());
        let plan = Dic2DPlan::with_subset(20, 20).with_strain(60.0, 5);

        // --- the pair path: one reference upload per frame, by construction ---
        assert_eq!(
            pair_device.reference_uploads(),
            0,
            "the warm-up must not count as a caller upload"
        );
        let pairs: Vec<Dic2DReport> = targets
            .iter()
            .map(|t| {
                correlate_2d_on_device(
                    Arc::clone(&reference),
                    Arc::clone(t),
                    pois.clone(),
                    &plan,
                    &mut pair_device,
                )
                .unwrap()
            })
            .collect();
        assert_eq!(
            pair_device.reference_uploads(),
            targets.len(),
            "the pair path sends the reference once per call -- that is the cost \
             the series exists to avoid"
        );

        // --- the series path: once, however many frames ---
        let mut series = DeviceSeries2D::open().unwrap();
        assert!(!series.has_reference());
        assert_eq!(series.dims(), (0, 0));
        series.set_reference(Arc::clone(&reference)).unwrap();
        assert!(series.has_reference());
        assert_eq!(series.dims(), (w, h));

        let frames: Vec<Dic2DReport> = targets
            .iter()
            .map(|t| {
                series
                    .correlate(Arc::clone(t), pois.clone(), &plan)
                    .unwrap()
            })
            .collect();

        assert_eq!(
            series.device().reference_uploads(),
            1,
            "the reference side must go up once for the whole series"
        );

        // --- and the answers must be the same ones ---
        for (i, (pair, one)) in pairs.iter().zip(&frames).enumerate() {
            assert_eq!(one.pois.len(), pair.pois.len(), "frame {i}");
            let pair_names: Vec<&str> = pair.stages.iter().map(|s| s.stage).collect();
            let one_names: Vec<&str> = one.stages.iter().map(|s| s.stage).collect();
            assert_eq!(
                one_names, pair_names,
                "frame {i} ran a different set of stages, so the series is not \
                 the same pipeline with a cheaper upload"
            );

            let mut worst_uv = 0.0f32;
            let mut worst_zncc = 0.0f32;
            for (a, b) in pair.pois.iter().zip(&one.pois) {
                assert_eq!(
                    a.result.zncc > 0.0,
                    b.result.zncc > 0.0,
                    "frame {i}: one path rejected a POI the other accepted at ({}, {})",
                    a.location.x,
                    a.location.y
                );
                worst_uv = worst_uv.max(
                    ((a.deformation.u - b.deformation.u).powi(2)
                        + (a.deformation.v - b.deformation.v).powi(2))
                    .sqrt(),
                );
                worst_zncc = worst_zncc.max((a.result.zncc - b.result.zncc).abs());
            }
            assert!(
                worst_uv < 1e-5,
                "frame {i}: the two entry points disagree by {worst_uv} px -- the \
                 upload schedule is not supposed to change the answer"
            );
            assert!(worst_zncc < 1e-6, "frame {i}: worst |dZNCC| {worst_zncc}");
            eprintln!("frame {i}: worst |du,dv| {worst_uv:.3e} px, |dZNCC| {worst_zncc:.3e}");
        }

        // The field still has to be the one that was applied, on the last frame
        // as much as the first: a series that stopped refreshing the target
        // would agree with itself and be wrong.
        let last = frames.last().unwrap();
        let (u, v) = shifts[shifts.len() - 1];
        let mean_u =
            last.pois.iter().map(|p| p.deformation.u).sum::<f32>() / last.pois.len() as f32;
        let mean_v =
            last.pois.iter().map(|p| p.deformation.v).sum::<f32>() / last.pois.len() as f32;
        assert!((mean_u - u).abs() < 0.05, "mean u {mean_u}, applied {u}");
        assert!((mean_v - v).abs() < 0.05, "mean v {mean_v}, applied {v}");
    }

    /// The series must refuse the two things it cannot honestly serve: a target
    /// that is not the reference's size, and a target before any reference.
    ///
    /// Both are refused rather than guessed at.  A size mismatch would otherwise
    /// read the target index-for-index against a reference of a different shape
    /// and return a believable field, and a missing reference would need a size
    /// that does not exist yet.
    #[cfg(feature = "gpu")]
    #[test]
    fn the_device_series_refuses_a_target_it_cannot_pair() {
        let mut series = match device_series_or_skip() {
            Some(s) => s,
            None => return,
        };

        let plan = Dic2DPlan::with_subset(20, 20);
        let (r, t) = images(128, 128, 1.0, 0.0);
        let pois = grid_poi_2d(40.0, 88.0, 16.0, 40.0, 88.0, 16.0);

        let err = series
            .correlate(Arc::clone(&t), pois.clone(), &plan)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("set_reference"),
            "a frame before any reference should say what to call first: {err}"
        );

        series.set_reference(r).unwrap();
        let (big, _) = images(160, 160, 1.0, 0.0);
        let err = series.correlate(big, pois, &plan).unwrap_err().to_string();
        assert!(
            err.contains("128x128") && err.contains("160x160"),
            "the size mismatch should name both sizes: {err}"
        );

        // And the plan check still applies to a series frame -- the device
        // cannot do IC-GN 2nd-order however the images arrived.
        let (_, t) = images(128, 128, 1.0, 0.0);
        let plan = Dic2DPlan {
            refinement: Refinement::Icgn2,
            outliers: None,
            ..Dic2DPlan::with_subset(20, 20)
        };
        let err = series
            .correlate(t, grid_poi_2d(40.0, 88.0, 16.0, 40.0, 88.0, 16.0), &plan)
            .unwrap_err()
            .to_string();
        assert!(err.contains("icgn2"), "{err}");
    }
}
