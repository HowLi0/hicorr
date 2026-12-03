//! Which quantity to plot when writing a dense map.
//!
//! Mirrors the original implementation's `enum OutputVariable` so that the numeric codes in an
//! existing script or config file keep their meaning, but exposes it as a real
//! enum with [`OutputVariable::from_code`] / [`OutputVariable::code`] for
//! round-tripping.
//!
//! The important difference from the reference is what happens when a variable
//! does not exist for a given POI kind.  the original implementation's `saveMap2D` ends in
//! `default: return;`, which returns *before* the output stream is opened -- so
//! asking for `w` on a 2D result produces **no file at all**, with no message.
//! Here the extraction returns `Option` and the writer turns `None` into a
//! [`CorrError`](hicorr_core::error::CorrError).  A silent no-op is the kind of
//! thing that gets discovered a week later in a batch job.

use hicorr_core::poi::{Poi2D, StereoPoi, Poi3D};

/// Fold a name to its lookup key: lower case, with spaces, underscores and
/// hyphens removed.  `"R1R2 ZNCC"`, `"r1r2_zncc"` and `"r1r2-zncc"` all become
/// `"r1r2zncc"`.
fn normalise_name(name: &str) -> String {
    name.chars()
        .filter(|c| !matches!(c, ' ' | '_' | '-'))
        .flat_map(char::to_lowercase)
        .collect()
}

/// A scalar that can be extracted from a POI and written to a map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OutputVariable {
    /// `u` displacement.
    U,
    /// `v` displacement.
    V,
    /// `w` displacement (3D / stereo only).
    W,
    /// Strain `e_xx`.
    Exx,
    /// Strain `e_yy`.
    Eyy,
    /// Strain `e_zz` (3D / stereo only).
    Ezz,
    /// Strain `e_xy`.
    Exy,
    /// Strain `e_yz` (3D / stereo only).
    Eyz,
    /// Strain `e_zx` (3D / stereo only).
    Ezx,
    /// Correlation quality.
    ///
    /// For [`Poi2D`] and [`Poi3D`] this is the reference-to-target ZNCC.  For
    /// [`StereoPoi`] it is the *temporal* ZNCC of view 1 (`r1t1`), which is what
    /// the reference plots for `zncc` in `saveMap2DS` -- the stereo matching
    /// quality has its own code, [`OutputVariable::ZnccR1R2`].
    Zncc,
    /// ZNCC between the two reference views (stereo only).
    ZnccR1R2,
    /// ZNCC between reference view 1 and target view 2 (stereo only).
    ZnccR1T2,
    /// Final `||delta_p||` of the iteration.
    DeformationIncrement,
    /// Number of iterations performed.
    IterationStep,
    /// Number of features collected near the POI.
    FeatureNearby,
    /// Displacement gradient `u_x`.
    Ux,
    /// Displacement gradient `u_y`.
    Uy,
    /// Displacement gradient `u_z` (3D only).
    Uz,
    /// Displacement gradient `v_x`.
    Vx,
    /// Displacement gradient `v_y`.
    Vy,
    /// Displacement gradient `v_z` (3D only).
    Vz,
    /// Displacement gradient `w_x` (3D only).
    Wx,
    /// Displacement gradient `w_y` (3D only).
    Wy,
    /// Displacement gradient `w_z` (3D only).
    Wz,
    /// Magnitude of the displacement vector.
    ///
    /// `sqrt(u² + v²)` on a 2D POI, `sqrt(u² + v² + w²)` on a 3D or stereo one,
    /// in the same unit the components carry. It is the quantity to plot when
    /// the question is "how far did this point move" rather than "how far in
    /// which direction", and it is the one that makes a rigid-body translation
    /// look like one field instead of two.
    ///
    /// # An extension, not a port
    ///
    /// The original implementation's `enum OutputVariable` stops at 24, so this has no reference
    /// meaning. It is appended rather than inserted, and code `25` is therefore
    /// *not* an the original implementation code -- a file or script written against the reference
    /// cannot produce it, and [`OutputVariable::from_code`] returning it is a
    /// deliberate widening rather than a misreading of the reference's table.
    ///
    /// It is derived: nothing new is measured, so it can be added to or removed
    /// from any output without changing a correlation.
    Magnitude,
}

impl OutputVariable {
    /// The numeric code from the original implementation's `enum OutputVariable`.
    pub const fn code(self) -> i32 {
        match self {
            OutputVariable::U => 1,
            OutputVariable::V => 2,
            OutputVariable::W => 3,
            OutputVariable::Exx => 4,
            OutputVariable::Eyy => 5,
            OutputVariable::Ezz => 6,
            OutputVariable::Exy => 7,
            OutputVariable::Eyz => 8,
            OutputVariable::Ezx => 9,
            OutputVariable::Zncc => 10,
            OutputVariable::ZnccR1R2 => 11,
            OutputVariable::ZnccR1T2 => 12,
            OutputVariable::DeformationIncrement => 13,
            OutputVariable::IterationStep => 14,
            OutputVariable::FeatureNearby => 15,
            OutputVariable::Ux => 16,
            OutputVariable::Uy => 17,
            OutputVariable::Uz => 18,
            OutputVariable::Vx => 19,
            OutputVariable::Vy => 20,
            OutputVariable::Vz => 21,
            OutputVariable::Wx => 22,
            OutputVariable::Wy => 23,
            OutputVariable::Wz => 24,
            OutputVariable::Magnitude => 25,
        }
    }

    /// Parse a variable from a name.
    ///
    /// Accepts the spellings a caller is likely to write on a command line or
    /// in a config file: case-insensitive, and ignoring spaces, underscores and
    /// hyphens.  So `u`, `U`, `ZNCC`, `zncc`, `r1r2_zncc`, `R1R2 ZNCC` and
    /// `convergence` all resolve, as do the Rust variant names (`exx`,
    /// `deformation_increment`, `zncc_r1r2`).
    ///
    /// The numeric codes from [`OutputVariable::code`] are also accepted, so a
    /// caller who has an the original implementation `enum` value to hand can pass it directly.
    pub fn from_name(name: &str) -> Option<Self> {
        let trimmed = name.trim();
        // Try the numeric code first, on the *unfolded* input: folding strips
        // `-`, which would turn `-1` into a valid code `1`.
        if let Ok(code) = trimmed.parse::<i32>() {
            return OutputVariable::from_code(code);
        }
        let key = normalise_name(trimmed);
        if key.is_empty() {
            return None;
        }
        if let Some(v) = OutputVariable::ALL
            .into_iter()
            .find(|v| normalise_name(v.name()) == key)
        {
            return Some(v);
        }
        // The variants whose human label is not their Rust name, and the
        // spellings a person reaches for before reading the list.
        Some(match key.as_str() {
            "deformationincrement" | "convergence" => OutputVariable::DeformationIncrement,
            "iterationstep" | "iteration" => OutputVariable::IterationStep,
            "featurenearby" | "feature" => OutputVariable::FeatureNearby,
            "znccr1r2" => OutputVariable::ZnccR1R2,
            "znccr1t2" => OutputVariable::ZnccR1T2,
            // `normalise_name` strips spaces, underscores and hyphens but not
            // bars, so the symbol arrives as `|d|` verbatim; the rest are the
            // words a person reaches for before reading the list.
            "magnitude" | "|d|" | "d" | "disp" | "displacement" | "total" | "absd" | "norm" => {
                OutputVariable::Magnitude
            }
            _ => return None,
        })
    }

    /// Parse the numeric code from the original implementation's enum.
    pub const fn from_code(code: i32) -> Option<Self> {
        Some(match code {
            1 => OutputVariable::U,
            2 => OutputVariable::V,
            3 => OutputVariable::W,
            4 => OutputVariable::Exx,
            5 => OutputVariable::Eyy,
            6 => OutputVariable::Ezz,
            7 => OutputVariable::Exy,
            8 => OutputVariable::Eyz,
            9 => OutputVariable::Ezx,
            10 => OutputVariable::Zncc,
            11 => OutputVariable::ZnccR1R2,
            12 => OutputVariable::ZnccR1T2,
            13 => OutputVariable::DeformationIncrement,
            14 => OutputVariable::IterationStep,
            15 => OutputVariable::FeatureNearby,
            16 => OutputVariable::Ux,
            17 => OutputVariable::Uy,
            18 => OutputVariable::Uz,
            19 => OutputVariable::Vx,
            20 => OutputVariable::Vy,
            21 => OutputVariable::Vz,
            22 => OutputVariable::Wx,
            23 => OutputVariable::Wy,
            24 => OutputVariable::Wz,
            25 => OutputVariable::Magnitude,
            _ => return None,
        })
    }

    /// The column label used in a result table header.
    pub const fn name(self) -> &'static str {
        match self {
            OutputVariable::U => "u",
            OutputVariable::V => "v",
            OutputVariable::W => "w",
            OutputVariable::Exx => "exx",
            OutputVariable::Eyy => "eyy",
            OutputVariable::Ezz => "ezz",
            OutputVariable::Exy => "exy",
            OutputVariable::Eyz => "eyz",
            OutputVariable::Ezx => "ezx",
            OutputVariable::Zncc => "ZNCC",
            OutputVariable::ZnccR1R2 => "r1r2 ZNCC",
            OutputVariable::ZnccR1T2 => "r1t2 ZNCC",
            OutputVariable::DeformationIncrement => "convergence",
            OutputVariable::IterationStep => "iteration",
            OutputVariable::FeatureNearby => "feature",
            OutputVariable::Ux => "ux",
            OutputVariable::Uy => "uy",
            OutputVariable::Uz => "uz",
            OutputVariable::Vx => "vx",
            OutputVariable::Vy => "vy",
            OutputVariable::Vz => "vz",
            OutputVariable::Wx => "wx",
            OutputVariable::Wy => "wy",
            OutputVariable::Wz => "wz",
            // A word, not a symbol: this label is also the CSV header and the
            // `--map` argument, and `|d|` survives neither round trip.
            OutputVariable::Magnitude => "magnitude",
        }
    }

    /// The physical unit of the quantity, or `None` when it has none.
    ///
    /// # Why the displacements say `px`
    ///
    /// Because that is what they are *at this point in the pipeline*: the
    /// correlator works in pixels, and a calibration is what turns a pixel
    /// displacement into a millimetre one -- later, in a different crate. A
    /// label that guessed `mm` would be wrong for every uncalibrated project,
    /// and wrong in the direction that matters (a number that looks physical
    /// and is not).
    ///
    /// # Why there is no `label` here
    ///
    /// Because the display names are Chinese and this crate has no user-facing
    /// text: `docs/ui/03-backend-binding.md` §4 gap 13 asked for
    /// `{label_zh, unit}`, and the label half belongs in the front end's
    /// label table like every other string the interface shows. See the S5
    /// section of that document for the deviation. `unit` stays because it is
    /// language-neutral and belongs with the definition it describes.
    pub const fn unit(self) -> Option<&'static str> {
        match self {
            OutputVariable::U
            | OutputVariable::V
            | OutputVariable::W
            | OutputVariable::Magnitude
            | OutputVariable::DeformationIncrement => Some("px"),
            // Strains, correlation qualities, counts and the shape-function
            // gradients are all dimensionless. `None` rather than `""` so a
            // caller drawing a colour bar can tell "no unit" from "empty
            // string", which is the same distinction `value_of_2d`'s `None`
            // draws for "this quantity does not exist here".
            _ => None,
        }
    }

    /// Extract the quantity from a 2D POI, or `None` if it does not exist there.
    pub fn value_of_2d(self, p: &Poi2D) -> Option<f32> {
        Some(match self {
            OutputVariable::U => p.deformation.u,
            OutputVariable::V => p.deformation.v,
            OutputVariable::Exx => p.strain.exx,
            OutputVariable::Eyy => p.strain.eyy,
            OutputVariable::Exy => p.strain.exy,
            OutputVariable::Zncc => p.result.zncc,
            OutputVariable::DeformationIncrement => p.result.convergence,
            OutputVariable::IterationStep => p.result.iteration,
            OutputVariable::FeatureNearby => p.result.feature,
            OutputVariable::Ux => p.deformation.ux,
            OutputVariable::Uy => p.deformation.uy,
            OutputVariable::Vx => p.deformation.vx,
            OutputVariable::Vy => p.deformation.vy,
            OutputVariable::Magnitude => p.deformation.u.hypot(p.deformation.v),
            _ => return None,
        })
    }

    /// Extract the quantity from a stereo POI, or `None` if it does not exist.
    pub fn value_of_2ds(self, p: &StereoPoi) -> Option<f32> {
        Some(match self {
            OutputVariable::U => p.deformation.u,
            OutputVariable::V => p.deformation.v,
            OutputVariable::W => p.deformation.w,
            OutputVariable::Exx => p.strain.exx,
            OutputVariable::Eyy => p.strain.eyy,
            OutputVariable::Ezz => p.strain.ezz,
            OutputVariable::Exy => p.strain.exy,
            OutputVariable::Eyz => p.strain.eyz,
            OutputVariable::Ezx => p.strain.ezx,
            // Matches the reference: the bare `zncc` code plots the temporal
            // view-1 correlation, not the stereo matching quality.
            OutputVariable::Zncc => p.result.r1t1_zncc,
            OutputVariable::ZnccR1R2 => p.result.r1r2_zncc,
            OutputVariable::ZnccR1T2 => p.result.r1t2_zncc,
            OutputVariable::Magnitude => p
                .deformation
                .u
                .hypot(p.deformation.v)
                .hypot(p.deformation.w),
            _ => return None,
        })
    }

    /// Extract the quantity from a 3D POI, or `None` if it does not exist.
    pub fn value_of_3d(self, p: &Poi3D) -> Option<f32> {
        Some(match self {
            OutputVariable::U => p.deformation.u,
            OutputVariable::V => p.deformation.v,
            OutputVariable::W => p.deformation.w,
            OutputVariable::Exx => p.strain.exx,
            OutputVariable::Eyy => p.strain.eyy,
            OutputVariable::Ezz => p.strain.ezz,
            OutputVariable::Exy => p.strain.exy,
            OutputVariable::Eyz => p.strain.eyz,
            OutputVariable::Ezx => p.strain.ezx,
            OutputVariable::Zncc => p.result.zncc,
            OutputVariable::DeformationIncrement => p.result.convergence,
            OutputVariable::IterationStep => p.result.iteration,
            OutputVariable::FeatureNearby => p.result.feature,
            OutputVariable::Ux => p.deformation.ux,
            OutputVariable::Uy => p.deformation.uy,
            OutputVariable::Uz => p.deformation.uz,
            OutputVariable::Vx => p.deformation.vx,
            OutputVariable::Vy => p.deformation.vy,
            OutputVariable::Vz => p.deformation.vz,
            OutputVariable::Wx => p.deformation.wx,
            OutputVariable::Wy => p.deformation.wy,
            OutputVariable::Wz => p.deformation.wz,
            OutputVariable::Magnitude => p
                .deformation
                .u
                .hypot(p.deformation.v)
                .hypot(p.deformation.w),
            _ => return None,
        })
    }

    /// Every variant, in code order.
    pub const ALL: [OutputVariable; 25] = [
        OutputVariable::U,
        OutputVariable::V,
        OutputVariable::W,
        OutputVariable::Exx,
        OutputVariable::Eyy,
        OutputVariable::Ezz,
        OutputVariable::Exy,
        OutputVariable::Eyz,
        OutputVariable::Ezx,
        OutputVariable::Zncc,
        OutputVariable::ZnccR1R2,
        OutputVariable::ZnccR1T2,
        OutputVariable::DeformationIncrement,
        OutputVariable::IterationStep,
        OutputVariable::FeatureNearby,
        OutputVariable::Ux,
        OutputVariable::Uy,
        OutputVariable::Uz,
        OutputVariable::Vx,
        OutputVariable::Vy,
        OutputVariable::Vz,
        OutputVariable::Wx,
        OutputVariable::Wy,
        OutputVariable::Wz,
        OutputVariable::Magnitude,
    ];
}

impl std::fmt::Display for OutputVariable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

// ---------------------------------------------------------------------------
// Table columns
// ---------------------------------------------------------------------------

/// Which axis of a POI's position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Axis {
    /// The `x` coordinate.
    X,
    /// The `y` coordinate.
    Y,
    /// The `z` coordinate.  Only a volumetric POI, or a reconstructed stereo
    /// one, has a meaningful value here.
    Z,
}

impl Axis {
    /// The column label.
    pub const fn name(self) -> &'static str {
        match self {
            Axis::X => "x",
            Axis::Y => "y",
            Axis::Z => "z",
        }
    }

    /// All three, in the order a table writes them.
    pub const ALL: [Axis; 3] = [Axis::X, Axis::Y, Axis::Z];
}

/// A column of a selected-column result table.
///
/// The specification's 列 list is the three coordinates plus the
/// [`OutputVariable`]s, which is why this is a wrapper rather than a longer
/// `OutputVariable`: a *position* is not a correlation output. Folding `x` into
/// that enum would put it in the list of names `--map` accepts, where it has no
/// meaning -- a map of the x coordinate is a picture of the grid, not of the
/// measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TableColumn {
    /// A position coordinate.
    Coordinate(Axis),
    /// One of the correlation outputs.
    Variable(OutputVariable),
}

impl TableColumn {
    /// The column label used in the header.
    pub const fn name(self) -> &'static str {
        match self {
            TableColumn::Coordinate(axis) => axis.name(),
            TableColumn::Variable(v) => v.name(),
        }
    }

    /// The physical unit, or `None` when there is none.
    pub const fn unit(self) -> Option<&'static str> {
        match self {
            // A position is in pixels for exactly the reason a displacement is:
            // the calibration that would make it millimetres happens later.
            TableColumn::Coordinate(_) => Some("px"),
            TableColumn::Variable(v) => v.unit(),
        }
    }

    /// Look a column up by the name a header would carry.
    ///
    /// The three coordinates are matched case-insensitively and *before* the
    /// variables, so that `x` is the position rather than a rejected variable
    /// name. A variable's numeric code is accepted too, through
    /// [`OutputVariable::from_name`].
    pub fn from_name(name: &str) -> Option<Self> {
        let trimmed = name.trim();
        for axis in Axis::ALL {
            if trimmed.eq_ignore_ascii_case(axis.name()) {
                return Some(TableColumn::Coordinate(axis));
            }
        }
        OutputVariable::from_name(trimmed).map(TableColumn::Variable)
    }

    /// The value at this column for a 2D POI, or `None` if it has no such
    /// column -- `z`, `w` and the out-of-plane strains, for instance.
    pub fn value_of_2d(self, p: &Poi2D) -> Option<f32> {
        Some(match self {
            TableColumn::Coordinate(Axis::X) => p.location.x,
            TableColumn::Coordinate(Axis::Y) => p.location.y,
            TableColumn::Coordinate(Axis::Z) => return None,
            TableColumn::Variable(v) => return v.value_of_2d(p),
        })
    }

    /// The value at this column for a stereo POI, or `None` if it has none.
    ///
    /// # Why `z` is the reference-frame coordinate
    ///
    /// A stereo POI's `location` is 2D -- it is where the point sits in view 1,
    /// which is what [`IO2D::save_table_2ds`](crate::IO2D::save_table_2ds)
    /// writes as `x`/`y` and what this returns for those two axes, so that the
    /// two agree. There is therefore no `location.z`, and the only z a stereo
    /// POI has is the *reconstructed* one. `ref_coor` is the reference-frame
    /// point, which is the one a displacement field is measured from.
    pub fn value_of_2ds(self, p: &StereoPoi) -> Option<f32> {
        Some(match self {
            TableColumn::Coordinate(Axis::X) => p.location.x,
            TableColumn::Coordinate(Axis::Y) => p.location.y,
            TableColumn::Coordinate(Axis::Z) => p.ref_coor.z,
            TableColumn::Variable(v) => return v.value_of_2ds(p),
        })
    }

    /// The value at this column for a 3D POI, or `None` if it has none.
    pub fn value_of_3d(self, p: &Poi3D) -> Option<f32> {
        Some(match self {
            TableColumn::Coordinate(Axis::X) => p.location.x,
            TableColumn::Coordinate(Axis::Y) => p.location.y,
            TableColumn::Coordinate(Axis::Z) => p.location.z,
            TableColumn::Variable(v) => return v.value_of_3d(p),
        })
    }

    /// Every column, in the order the specification lists them: the three
    /// coordinates, then the variables in code order.
    pub const ALL: [TableColumn; 28] = [
        TableColumn::Coordinate(Axis::X),
        TableColumn::Coordinate(Axis::Y),
        TableColumn::Coordinate(Axis::Z),
        TableColumn::Variable(OutputVariable::U),
        TableColumn::Variable(OutputVariable::V),
        TableColumn::Variable(OutputVariable::W),
        TableColumn::Variable(OutputVariable::Exx),
        TableColumn::Variable(OutputVariable::Eyy),
        TableColumn::Variable(OutputVariable::Ezz),
        TableColumn::Variable(OutputVariable::Exy),
        TableColumn::Variable(OutputVariable::Eyz),
        TableColumn::Variable(OutputVariable::Ezx),
        TableColumn::Variable(OutputVariable::Zncc),
        TableColumn::Variable(OutputVariable::ZnccR1R2),
        TableColumn::Variable(OutputVariable::ZnccR1T2),
        TableColumn::Variable(OutputVariable::DeformationIncrement),
        TableColumn::Variable(OutputVariable::IterationStep),
        TableColumn::Variable(OutputVariable::FeatureNearby),
        TableColumn::Variable(OutputVariable::Ux),
        TableColumn::Variable(OutputVariable::Uy),
        TableColumn::Variable(OutputVariable::Uz),
        TableColumn::Variable(OutputVariable::Vx),
        TableColumn::Variable(OutputVariable::Vy),
        TableColumn::Variable(OutputVariable::Vz),
        TableColumn::Variable(OutputVariable::Wx),
        TableColumn::Variable(OutputVariable::Wy),
        TableColumn::Variable(OutputVariable::Wz),
        TableColumn::Variable(OutputVariable::Magnitude),
    ];
}

impl std::fmt::Display for TableColumn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_round_trip() {
        for v in OutputVariable::ALL {
            assert_eq!(OutputVariable::from_code(v.code()), Some(v));
        }
        assert_eq!(OutputVariable::from_code(0), None);
        assert_eq!(OutputVariable::from_code(26), None);
        assert_eq!(OutputVariable::from_code(-1), None);
    }

    /// The units are what a colour bar prints, so the ones that have a unit
    /// must say so and the dimensionless ones must not invent one.
    ///
    /// The displacements are the interesting case: they are pixels here and
    /// only become millimetres after a calibration, so `px` is the honest
    /// answer and `mm` would be a number that looks physical and is not.
    #[test]
    fn units_are_pixels_or_nothing() {
        assert_eq!(OutputVariable::U.unit(), Some("px"));
        assert_eq!(OutputVariable::V.unit(), Some("px"));
        assert_eq!(OutputVariable::W.unit(), Some("px"));
        assert_eq!(OutputVariable::Magnitude.unit(), Some("px"));
        assert_eq!(OutputVariable::DeformationIncrement.unit(), Some("px"));

        for v in [
            OutputVariable::Exx,
            OutputVariable::Eyy,
            OutputVariable::Ezz,
            OutputVariable::Exy,
            OutputVariable::Eyz,
            OutputVariable::Ezx,
            OutputVariable::Zncc,
            OutputVariable::ZnccR1R2,
            OutputVariable::ZnccR1T2,
            OutputVariable::IterationStep,
            OutputVariable::FeatureNearby,
            OutputVariable::Ux,
            OutputVariable::Wz,
        ] {
            assert_eq!(v.unit(), None, "{v:?} is dimensionless");
        }
    }

    /// Every variable has to answer `unit` and `name` without panicking, so
    /// that adding a variant and forgetting one of the tables is a compile
    /// error rather than a hole in a dropdown.
    #[test]
    fn every_variable_names_and_units_itself() {
        for v in OutputVariable::ALL {
            assert!(!v.name().is_empty(), "{v:?} has no column label");
            assert_eq!(
                OutputVariable::from_name(v.name()),
                Some(v),
                "{v:?} does not round-trip through its own name"
            );
        }
    }

    /// The magnitude is the length of the displacement vector, in the same
    /// unit its components carry.
    ///
    /// It is the one output that has to work on every POI kind, because that is
    /// why it exists: "how far did this point move" is a question about a 2D
    /// field, a stereo field and a volume alike, and answering it by plotting
    /// `u` and `v` side by side answers it only for a translation along an
    /// axis.
    #[test]
    fn the_magnitude_is_the_length_of_the_displacement() {
        let mut p = Poi2D::new(0.0, 0.0);
        p.deformation.u = 3.0;
        p.deformation.v = 4.0;
        assert_eq!(OutputVariable::Magnitude.value_of_2d(&p), Some(5.0));

        // A reference frame correlated against itself is a flat zero field, not
        // a missing one: `Some(0.0)`, so the map draws one colour instead of
        // reporting "no value in any cell".
        let still = Poi2D::new(0.0, 0.0);
        assert_eq!(OutputVariable::Magnitude.value_of_2d(&still), Some(0.0));

        let mut q = Poi3D::new(0.0, 0.0, 0.0);
        q.deformation.u = 1.0;
        q.deformation.v = 2.0;
        q.deformation.w = 2.0;
        assert_eq!(OutputVariable::Magnitude.value_of_3d(&q), Some(3.0));

        // The spellings a person types before reading the list.
        for name in ["magnitude", "|d|", "d", "disp", "total"] {
            assert_eq!(
                OutputVariable::from_name(name),
                Some(OutputVariable::Magnitude),
                "{name} does not reach the magnitude"
            );
        }
    }

    /// `ALL` is the specification's 列 list: three coordinates then 24
    /// variables, and a column that is in the list must be reachable by the
    /// name it prints, or a saved column set could not be read back.
    #[test]
    fn table_columns_round_trip_through_their_names() {
        assert_eq!(TableColumn::ALL.len(), 28);
        let mut seen = std::collections::HashSet::new();
        for c in TableColumn::ALL {
            assert!(
                seen.insert(c.name()),
                "{c:?} repeats the label {}",
                c.name()
            );
            assert_eq!(TableColumn::from_name(c.name()), Some(c), "{c:?}");
        }
        // And the coordinates lead, because a table without a position is a
        // column of numbers with nothing to attach them to.
        assert_eq!(TableColumn::ALL[0].name(), "x");
        assert_eq!(TableColumn::ALL[1].name(), "y");
        assert_eq!(TableColumn::ALL[2].name(), "z");
    }

    /// `x` must be the coordinate, not a rejected variable name.
    ///
    /// This is the collision the wrapper exists to resolve: `x` is not an
    /// `OutputVariable`, so a lookup that only consulted the variables would
    /// refuse the single most common column in a result table.
    #[test]
    fn a_coordinate_name_is_a_coordinate() {
        assert_eq!(
            TableColumn::from_name("x"),
            Some(TableColumn::Coordinate(Axis::X))
        );
        assert_eq!(
            TableColumn::from_name("Z"),
            Some(TableColumn::Coordinate(Axis::Z)),
            "the coordinate names are case-insensitive"
        );
        assert_eq!(
            TableColumn::from_name("zncc"),
            Some(TableColumn::Variable(OutputVariable::Zncc))
        );
        assert_eq!(
            TableColumn::from_name("11"),
            Some(TableColumn::Variable(OutputVariable::ZnccR1R2)),
            "a numeric code still selects the variable"
        );
        assert_eq!(TableColumn::from_name("nonsense"), None);
    }

    /// A column that a POI kind does not have answers `None` rather than a
    /// zero, because a zero in a table is a measurement and "there is no such
    /// column" is not.
    #[test]
    fn columns_a_poi_kind_lacks_are_absent() {
        let p2 = Poi2D::new(1.0, 2.0);
        assert_eq!(TableColumn::Coordinate(Axis::Z).value_of_2d(&p2), None);
        assert_eq!(
            TableColumn::Variable(OutputVariable::W).value_of_2d(&p2),
            None
        );
        assert_eq!(TableColumn::Coordinate(Axis::X).value_of_2d(&p2), Some(1.0));
        assert_eq!(TableColumn::Coordinate(Axis::Y).value_of_2d(&p2), Some(2.0));

        let p3 = Poi3D::new(1.0, 2.0, 3.0);
        assert_eq!(TableColumn::Coordinate(Axis::Z).value_of_3d(&p3), Some(3.0));
    }

    /// A stereo POI's `z` is the reconstructed one, because its `location` is
    /// 2D. Pinned here because it is the one place this type has to guess.
    #[test]
    fn a_stereo_pois_z_is_the_reference_coordinate() {
        let mut p = StereoPoi::new(10.0, 20.0);
        p.ref_coor = hicorr_core::point::Point3D::new(1.0, 2.0, 3.0);

        assert_eq!(
            TableColumn::Coordinate(Axis::X).value_of_2ds(&p),
            Some(10.0)
        );
        assert_eq!(
            TableColumn::Coordinate(Axis::Y).value_of_2ds(&p),
            Some(20.0)
        );
        assert_eq!(TableColumn::Coordinate(Axis::Z).value_of_2ds(&p), Some(3.0));
    }

    #[test]
    fn codes_match_the_reference_enum() {
        assert_eq!(OutputVariable::U.code(), 1);
        assert_eq!(OutputVariable::W.code(), 3);
        assert_eq!(OutputVariable::Exx.code(), 4);
        assert_eq!(OutputVariable::Ezx.code(), 9);
        assert_eq!(OutputVariable::Zncc.code(), 10);
        assert_eq!(OutputVariable::ZnccR1R2.code(), 11);
        assert_eq!(OutputVariable::ZnccR1T2.code(), 12);
        assert_eq!(OutputVariable::DeformationIncrement.code(), 13);
        assert_eq!(OutputVariable::IterationStep.code(), 14);
        assert_eq!(OutputVariable::FeatureNearby.code(), 15);
        assert_eq!(OutputVariable::Ux.code(), 16);
        assert_eq!(OutputVariable::Wz.code(), 24);
    }

    #[test]
    fn two_dimensional_variables_are_rejected_for_two_d_pois() {
        let p = Poi2D::new(1.0, 2.0);
        // Everything a 2D POI actually carries.
        for v in [
            OutputVariable::U,
            OutputVariable::V,
            OutputVariable::Exx,
            OutputVariable::Eyy,
            OutputVariable::Exy,
            OutputVariable::Zncc,
            OutputVariable::DeformationIncrement,
            OutputVariable::IterationStep,
            OutputVariable::FeatureNearby,
            OutputVariable::Ux,
            OutputVariable::Uy,
            OutputVariable::Vx,
            OutputVariable::Vy,
        ] {
            assert!(v.value_of_2d(&p).is_some(), "{v} should exist on a 2D POI");
        }
        // The rest do not: `w`, the out-of-plane strains, the two stereo ZNCCs
        // and the z-derivatives.
        for v in [
            OutputVariable::W,
            OutputVariable::Ezz,
            OutputVariable::Eyz,
            OutputVariable::Ezx,
            OutputVariable::ZnccR1R2,
            OutputVariable::ZnccR1T2,
            OutputVariable::Uz,
            OutputVariable::Vz,
            OutputVariable::Wx,
            OutputVariable::Wy,
            OutputVariable::Wz,
        ] {
            assert_eq!(v.value_of_2d(&p), None, "{v} should not exist on a 2D POI");
        }
    }

    #[test]
    fn stereo_zncc_maps_to_the_temporal_value() {
        let mut p = StereoPoi::new(1.0, 2.0);
        p.result.r1r2_zncc = 0.1;
        p.result.r1t1_zncc = 0.2;
        p.result.r1t2_zncc = 0.3;
        assert_eq!(OutputVariable::Zncc.value_of_2ds(&p), Some(0.2));
        assert_eq!(OutputVariable::ZnccR1R2.value_of_2ds(&p), Some(0.1));
        assert_eq!(OutputVariable::ZnccR1T2.value_of_2ds(&p), Some(0.3));
        // 2D-only gradient variables have no stereo meaning.
        assert_eq!(OutputVariable::Ux.value_of_2ds(&p), None);
        assert_eq!(OutputVariable::IterationStep.value_of_2ds(&p), None);
    }

    #[test]
    fn three_dimensional_variables_are_available_for_three_d_pois() {
        let p = Poi3D::new(1.0, 2.0, 3.0);
        for v in OutputVariable::ALL {
            // Everything except the stereo-only codes exists in 3D.
            let expected = !matches!(v, OutputVariable::ZnccR1R2 | OutputVariable::ZnccR1T2);
            assert_eq!(v.value_of_3d(&p).is_some(), expected, "{v}");
        }
    }

    #[test]
    fn names_are_stable() {
        assert_eq!(OutputVariable::U.name(), "u");
        assert_eq!(OutputVariable::Zncc.name(), "ZNCC");
        assert_eq!(OutputVariable::ZnccR1R2.name(), "r1r2 ZNCC");
        assert_eq!(OutputVariable::DeformationIncrement.name(), "convergence");
        assert_eq!(OutputVariable::IterationStep.name(), "iteration");
        assert_eq!(OutputVariable::FeatureNearby.name(), "feature");
        assert_eq!(OutputVariable::U.to_string(), "u");
    }

    #[test]
    fn every_variable_round_trips_through_its_name() {
        for v in OutputVariable::ALL {
            assert_eq!(OutputVariable::from_name(v.name()), Some(v), "{v}");
        }
    }

    #[test]
    fn names_are_matched_loosely() {
        // Case, spaces, underscores and hyphens are all insignificant.
        for spelling in ["u", "U", " u ", "u_", "zncc", "ZNCC", "Zncc"] {
            let expected = if spelling.contains('z') || spelling.contains('Z') {
                OutputVariable::Zncc
            } else {
                OutputVariable::U
            };
            assert_eq!(
                OutputVariable::from_name(spelling),
                Some(expected),
                "{spelling}"
            );
        }
        assert_eq!(
            OutputVariable::from_name("r1r2_zncc"),
            Some(OutputVariable::ZnccR1R2)
        );
        assert_eq!(
            OutputVariable::from_name("R1R2 ZNCC"),
            Some(OutputVariable::ZnccR1R2)
        );
        assert_eq!(
            OutputVariable::from_name("r1r2-zncc"),
            Some(OutputVariable::ZnccR1R2)
        );
        // The Rust variant names work too, for the three whose label differs.
        assert_eq!(
            OutputVariable::from_name("deformation_increment"),
            Some(OutputVariable::DeformationIncrement)
        );
        assert_eq!(
            OutputVariable::from_name("convergence"),
            Some(OutputVariable::DeformationIncrement)
        );
        assert_eq!(
            OutputVariable::from_name("iterationStep"),
            Some(OutputVariable::IterationStep)
        );
        assert_eq!(
            OutputVariable::from_name("feature_nearby"),
            Some(OutputVariable::FeatureNearby)
        );
    }

    #[test]
    fn numeric_names_are_treated_as_codes() {
        for v in OutputVariable::ALL {
            assert_eq!(
                OutputVariable::from_name(&v.code().to_string()),
                Some(v),
                "code {}",
                v.code()
            );
        }
    }

    #[test]
    fn unknown_names_are_rejected() {
        // A negative number is not a code, and folding the sign away must not
        // turn it into one.
        // `25` is the magnitude now, so the first code past the end is `26`.
        for bad in ["", "   ", "nope", "26", "-1", "uu", "0"] {
            assert_eq!(OutputVariable::from_name(bad), None, "{bad:?}");
        }
    }
}
