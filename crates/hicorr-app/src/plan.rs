//! The plan in force, and the rules a form has to satisfy before it replaces it.
//!
//! The dialog is JavaScript, so the rules live here rather than in the page. A
//! number input's `min` / `max` is a hint -- a browser will happily let a paste
//! or a spinner step past it -- and a form that decides on its own whether a
//! subset radius is acceptable is a second copy of the solver's contract, which
//! is the thing this port exists to stop making.
//!
//! `check` is the ported half of the egui front end's `calcdialog.rs` (the
//! `hicorr-studio` crate, since removed). What is
//! missing from it is missing on purpose: the stereo, volumetric and device tabs
//! describe plans this build cannot run, and a form that validates a plan
//! nothing will execute is a form that teaches the wrong rules.

use serde::Serialize;

use hicorr::pipeline::Interpolant;
use hicorr::{Dic2DPlan, InitialGuess};

/// One field-level complaint.
///
/// `field` is a stable id the dialog keys its rows by (`rx`, `convergence`, …),
/// not a display name: the message is Chinese and belongs to the front end's
/// vocabulary, while the id is the wire contract and must not move when the
/// wording does.
#[derive(Serialize)]
pub struct Complaint {
    pub field: &'static str,
    pub message: String,
}

impl Complaint {
    fn new(field: &'static str, message: impl Into<String>) -> Self {
        Complaint {
            field,
            message: message.into(),
        }
    }
}

/// What a form needs after every edit: what is wrong, and what the numbers add
/// up to.
#[derive(Serialize)]
pub struct PlanCheck {
    pub complaints: Vec<Complaint>,
    /// `(2·rx + 1) · (2·ry + 1)` -- the samples one POI actually compares.
    pub subset_pixels: i64,
    /// `rx + ry`, the spec's rough margin. `Dic2DPlan::edge_margin` is the
    /// precise one (it adds the expected shift and the interpolant's border);
    /// this is the number D-050 tab 1 puts under the radii, so it is the one
    /// reported here.
    pub edge_margin: i32,
}

/// Every rule this build enforces, in tab order.
///
/// Field order matters: the dialog shows the first complaint as its summary
/// line, and a user who has broken two things should be pointed at the one
/// higher in the form.
pub fn check(plan: &Dic2DPlan) -> Vec<Complaint> {
    let mut out = Vec::new();

    // Tab 1 -- 子区与网格.
    let (rx, ry) = plan.subset_radius;
    if !(1..=512).contains(&rx) {
        out.push(Complaint::new("rx", "子区半径 RX 必须在 1…512 之间"));
    }
    if !(1..=512).contains(&ry) {
        out.push(Complaint::new("ry", "子区半径 RY 必须在 1…512 之间"));
    }

    // Tab 2 -- 初值与插值.
    //
    // No complaint for `initial_guess == Feature`: the keypoints are per frame
    // and are detected by the run itself, so a plan with none attached is the
    // ordinary state of "SIFT is selected". `Dic2DPlan::validate` would reject
    // it, which is why the run attaches them before validating anything.
    if !plan.interpolant.supports(plan.refinement) {
        // `Interpolant::supports` is the authority, not this message: it
        // accepts IC-GN 一阶 *and* IC-LM 一阶, which is not what "only the
        // first-order scheme" would suggest. Read from it, never restate it.
        out.push(Complaint::new(
            "interpolant",
            "局部 B 样条只支持 IC-GN 一阶与 IC-LM 一阶；换细化方法，或换回精确 B 样条",
        ));
    }

    // Tab 3 -- 迭代与收敛.
    if !(plan.convergence.is_finite() && plan.convergence > 0.0) {
        out.push(Complaint::new("convergence", "收敛阈值必须有限且大于 0"));
    }
    if plan.max_iterations == 0 {
        out.push(Complaint::new("max_iterations", "最大迭代次数至少为 1"));
    }
    if !(0.0..=1.0).contains(&plan.zncc_threshold) {
        out.push(Complaint::new("zncc", "有效 ZNCC 阈值必须在 0…1 之间"));
    }

    // Tab 5 -- 应变.
    if let Some(strain) = &plan.strain {
        if !(strain.subregion_radius.is_finite() && strain.subregion_radius > 0.0) {
            out.push(Complaint::new(
                "strain_radius",
                "应变邻域半径必须有限且大于 0",
            ));
        }
        // Three, not four: a 2D plane fit is three columns, so three rows
        // determine it. The stereo and volumetric fits need four and this build
        // has neither.
        if strain.neighbor_min < 3 {
            out.push(Complaint::new(
                "strain_neighbors",
                "平面拟合至少需要 3 个邻居",
            ));
        }
    }

    out
}

/// The solver's own contract, for a plan the form is about to install.
///
/// `Dic2DPlan::validate` refuses `initial_guess == Feature` without keypoints,
/// which is right for an API caller and wrong here: the keypoints are per frame
/// and the run detects them, so a plan that selects SIFT never has any attached.
/// Handing that plan straight to `validate` refused the one option the form was
/// offering -- the user picked SIFT and the footer said "no feature_keypoints
/// were supplied".
///
/// The substitution is `Feature -> Fftcc` and nothing else, so every other rule
/// still sees the plan the user built, including the pair-length rule, which
/// only applies when keypoints are actually there.
fn as_validated(plan: &Dic2DPlan) -> Dic2DPlan {
    let mut copy = plan.clone();
    if copy.initial_guess == InitialGuess::Feature && copy.feature_keypoints.is_none() {
        copy.initial_guess = InitialGuess::Fftcc;
    }
    copy
}

/// Validate a plan the way the run will, not the way the API does.
pub fn validate(plan: &Dic2DPlan) -> Result<(), String> {
    as_validated(plan).validate().map_err(|e| e.to_string())
}

/// The derived numbers the dialog shows under the radii.
pub fn derived(plan: &Dic2DPlan) -> (i64, i32) {
    let (rx, ry) = plan.subset_radius;
    let pixels = (2 * rx as i64 + 1) * (2 * ry as i64 + 1);
    (pixels, rx + ry)
}

/// Check a serialised plan and report.
pub fn check_value(plan: &serde_json::Value) -> Result<PlanCheck, String> {
    let plan = decode(plan)?;
    let (subset_pixels, edge_margin) = derived(&plan);
    Ok(PlanCheck {
        complaints: check(&plan),
        subset_pixels,
        edge_margin,
    })
}

/// Turn a value that came from the front end back into a plan.
///
/// A round trip, not a patch: the value started life as `serde_json::to_value`
/// of this same struct, so every field is present and a missing one means the
/// page dropped it. Failing loudly there is the point -- a `#[serde(default)]`
/// would turn a front-end bug into a silently reset parameter.
pub fn decode(value: &serde_json::Value) -> Result<Dic2DPlan, String> {
    serde_json::from_value(value.clone())
        .map_err(|error| format!("这份参数不是一份完整的 Dic2DPlan：{error}"))
}

/// One name per option, in the order the enum declares them.
///
/// Names, not labels: the labels are Chinese and this crate has no `t()`. What
/// matters is that the spelling is the solver's own -- `local-bspline`, not
/// `LocalBspline` -- so a value that comes back from the page parses.
#[derive(Serialize)]
pub struct PlanOptions {
    pub initial_guess: Vec<&'static str>,
    pub interpolant: Vec<&'static str>,
    pub refinement: Vec<&'static str>,
    pub strain_description: Vec<&'static str>,
    pub strain_approximation: Vec<&'static str>,
}

pub fn options() -> PlanOptions {
    use hicorr::hicorr_dic::strain::{StrainApproximation, StrainDescription};

    PlanOptions {
        // `none` is filtered out: it means "keep whatever the caller put in the
        // POI", which is a real choice for an API caller who seeds POIs and a
        // broken one for a user who cannot seed anything. Offering it here was
        // offering to start every subset from zero.
        initial_guess: InitialGuess::ALL
            .iter()
            .filter(|v| **v != InitialGuess::None)
            .map(|v| v.name())
            .collect(),
        interpolant: Interpolant::ALL.iter().map(|v| v.name()).collect(),
        refinement: hicorr::Refinement::ALL.iter().map(|v| v.name()).collect(),
        // These two have no `name()`: their wire spelling is serde's
        // `rename_all = "snake_case"`, and `each_strain_name_is_its_wire_spelling`
        // is what keeps this list and that attribute in step.
        strain_description: StrainDescription::ALL
            .iter()
            .map(|v| match v {
                StrainDescription::Lagrangian => "lagrangian",
                StrainDescription::Eulerian => "eulerian",
            })
            .collect(),
        strain_approximation: StrainApproximation::ALL
            .iter()
            .map(|v| match v {
                StrainApproximation::Cauchy => "cauchy",
                StrainApproximation::Green => "green",
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hicorr::StrainConfig;

    fn base() -> Dic2DPlan {
        Dic2DPlan::default()
    }

    /// The default plan must pass its own rules, or every dialog opens with a
    /// complaint the user did not cause.
    #[test]
    fn the_defaults_are_valid() {
        assert!(
            check(&base()).is_empty(),
            "the default plan trips a rule: {:?}",
            check(&base())
                .iter()
                .map(|c| &c.message)
                .collect::<Vec<_>>()
        );
    }

    /// The formula D-050 tab 1 prints, pinned. `(2rx+1)(2ry+1)` is the number of
    /// samples one POI compares, and a dialog that showed `rx·ry` would be off by
    /// a factor of four and look plausible.
    #[test]
    fn the_derived_pixel_count_is_the_specifications_formula() {
        let (pixels, margin) = derived(&Dic2DPlan::with_subset(20, 20));
        assert_eq!(pixels, 41 * 41);
        assert_eq!(margin, 40);

        let (pixels, margin) = derived(&Dic2DPlan::with_subset(8, 12));
        assert_eq!(pixels, 17 * 25);
        assert_eq!(margin, 20);
    }

    #[test]
    fn a_radius_of_zero_is_refused_by_name() {
        let complaints = check(&Dic2DPlan::with_subset(0, 20));
        assert_eq!(complaints.len(), 1);
        assert_eq!(complaints[0].field, "rx");
    }

    #[test]
    fn both_radii_are_reported_when_both_are_wrong() {
        // The plan's own `validate` stops at the first. A form marks rows, and
        // a user who fixes one and is told about the other has made two trips.
        let complaints = check(&Dic2DPlan::with_subset(0, -3));
        let fields: Vec<_> = complaints.iter().map(|c| c.field).collect();
        assert_eq!(fields, ["rx", "ry"]);
    }

    /// The local interpolant was written for the two schemes the original implementation's
    /// published 2D results use, and never extended. Which two is
    /// `Interpolant::supports`'s answer -- this test exists because the first
    /// version of the message said "IC-GN 一阶" and dropped IC-LM 一阶.
    #[test]
    fn local_bspline_refuses_the_schemes_it_was_not_written_for() {
        use hicorr::Refinement;

        for (refinement, ok) in [
            (Refinement::Icgn1, true),
            (Refinement::Iclm1, true),
            (Refinement::Icgn2, false),
            (Refinement::Iclm2, false),
            (Refinement::Nr1, false),
            (Refinement::None, false),
        ] {
            let plan = Dic2DPlan {
                interpolant: Interpolant::LocalBspline,
                refinement,
                ..base()
            };
            let complaints = check(&plan);
            assert_eq!(
                complaints.is_empty(),
                ok,
                "local-bspline with {refinement:?} should {}",
                if ok { "pass" } else { "be refused" }
            );
            if !ok {
                assert_eq!(complaints[0].field, "interpolant");
            }
        }
    }

    /// The 初始猜测 list is FFT-CC and SIFT, and nothing else.
    ///
    /// `none` is a real variant of the core enum and a broken choice here: it
    /// means "keep whatever the caller put in the POI", and this program never
    /// puts anything in.
    #[test]
    fn the_initial_guess_list_offers_no_none() {
        let options = options();
        assert_eq!(options.initial_guess, vec!["fftcc", "feature"]);
        assert!(
            !options.initial_guess.iter().any(|n| *n == "none"),
            "`none` is still offered"
        );
    }

    /// The plan that selects SIFT passes the solver's own validation.
    ///
    /// This is the one the user hit: `check` was fine and `validate` refused,
    /// so the dialog's 确定 came back with an English error about keypoints.
    #[test]
    fn a_sift_plan_passes_the_solvers_validation() {
        let plan = Dic2DPlan {
            initial_guess: InitialGuess::Feature,
            ..base()
        };
        assert!(
            validate(&plan).is_ok(),
            "a SIFT plan must validate: the run attaches the keypoints"
        );
        // And a plan that really is broken is still refused.
        let mut broken = base();
        broken.max_iterations = 0;
        assert!(
            validate(&broken).is_err(),
            "max_iterations = 0 must be refused"
        );
    }

    #[test]
    fn sift_without_keypoints_is_allowed() {
        // The keypoints are per frame and the run detects them, so a plan that
        // selects SIFT has none attached -- that is the ordinary state, not a
        // mistake to report. `Dic2DPlan::validate` would refuse it, which is why
        // the run attaches them before validating anything.
        let plan = Dic2DPlan {
            initial_guess: InitialGuess::Feature,
            ..base()
        };
        assert!(
            check(&plan).iter().all(|c| c.field != "initial_guess"),
            "selecting SIFT must not be a form error"
        );
    }

    #[test]
    fn a_zncc_threshold_outside_the_unit_interval_is_refused() {
        let plan = Dic2DPlan {
            zncc_threshold: 1.2,
            ..base()
        };
        assert_eq!(check(&plan)[0].field, "zncc");
    }

    #[test]
    fn strain_is_only_checked_when_it_is_on() {
        assert!(check(&base()).is_empty(), "strain is off by default");

        let plan = Dic2DPlan {
            strain: Some(StrainConfig {
                neighbor_min: 2,
                ..Default::default()
            }),
            ..base()
        };
        assert_eq!(check(&plan)[0].field, "strain_neighbors");
    }

    /// Every option name has to survive a round trip through serde, because
    /// that is the path it takes: `options()` → page → `decode`.
    #[test]
    fn every_option_name_parses_back_into_its_variant() {
        let opts = options();

        for name in &opts.initial_guess {
            assert!(InitialGuess::from_name(name).is_some(), "{name}");
        }
        for name in &opts.interpolant {
            assert!(Interpolant::from_name(name).is_some(), "{name}");
        }
        for name in &opts.refinement {
            assert!(hicorr::Refinement::from_name(name).is_some(), "{name}");
        }
    }

    /// `StrainDescription` and `StrainApproximation` have no `name()`, so their
    /// spelling in `options()` is a literal. This is what keeps the literal and
    /// serde's `rename_all` from drifting apart.
    #[test]
    fn each_strain_name_is_its_wire_spelling() {
        use hicorr::hicorr_dic::strain::{StrainApproximation, StrainDescription};

        for name in options().strain_description {
            let parsed: StrainDescription = serde_json::from_value(serde_json::json!(name))
                .unwrap_or_else(|e| panic!("`{name}` is not a StrainDescription: {e}"));
            assert_eq!(serde_json::to_value(parsed).unwrap(), name);
        }
        for name in options().strain_approximation {
            let parsed: StrainApproximation = serde_json::from_value(serde_json::json!(name))
                .unwrap_or_else(|e| panic!("`{name}` is not a StrainApproximation: {e}"));
            assert_eq!(serde_json::to_value(parsed).unwrap(), name);
        }
    }

    /// The round trip the dialog relies on: what `plan_current` sends must come
    /// back through `decode` unchanged.
    #[test]
    fn a_serialised_plan_decodes_back_to_itself() {
        let plan = Dic2DPlan {
            strain: Some(Default::default()),
            ..Dic2DPlan::with_subset(12, 18)
        };
        let value = serde_json::to_value(&plan).expect("Dic2DPlan serialises");
        assert_eq!(decode(&value).expect("and decodes"), plan);
    }

    /// A page that drops a field is a bug in the page, and it must not be
    /// mistaken for a request to reset that parameter.
    #[test]
    fn a_plan_missing_a_field_is_refused_rather_than_defaulted() {
        let mut value = serde_json::to_value(base()).expect("Dic2DPlan serialises");
        value
            .as_object_mut()
            .expect("an object")
            .remove("zncc_threshold");
        assert!(decode(&value).is_err());
    }
}
