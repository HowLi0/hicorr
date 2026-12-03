//! # hicorr-global
//!
//! Global (finite-element) DIC: one displacement field over the whole region of
//! interest, solved as a single least-squares problem.
//!
//! # Why this exists next to the subset pipeline
//!
//! The subset pipeline in `hicorr-dic` answers "what displacement, in this
//! patch?" once per POI, and then a neighbourhood fit differentiates the answer.
//! That is two smoothing operations in series, and it makes the strain's
//! resolution and its noise a single trade-off: a small neighbourhood resolves a
//! gradient and is noisy, a large one is quiet and blurs.
//!
//! Here the displacement is a bilinear field over a Q4 mesh, the unknowns are its
//! nodal values, and *every* pixel in the region constrains *every* node it
//! touches. The strain is the analytic derivative of the field, so it is smooth
//! by construction rather than by post-filtering, and its noise falls with the
//! element size instead of with a neighbourhood count.
//!
//! The trade it makes instead: the field can only represent what the mesh can.
//! A discontinuity inside an element is invisible, and an element that spans a
//! real strain gradient reports the average. The element size is therefore the
//! honest analogue of the virtual strain gauge, and it should be chosen with the
//! same care.
//!
//! # What is here
//!
//! * [`mesh`] -- the Q4 mesh, its shape functions, and the smoothing stiffness.
//! * [`solver`] -- [`GlobalDic`], the Gauss-Newton / conjugate-gradient solve,
//!   and [`GlobalReport`].
//!
//! # Example
//!
//! ```
//! use std::sync::Arc;
//! use hicorr_core::image::Image2D;
//! use hicorr_core::poi::grid_poi_2d;
//! use hicorr_global::{GlobalDic, GlobalPlan, Mesh};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let pattern = |y: usize, x: usize| {
//!     128.0 + 40.0 * (0.3 * x as f32 + 0.2 * y as f32).cos()
//! };
//! let reference = Arc::new(Image2D::from_fn(200, 200, pattern));
//! // A one-pixel shift of the same pattern.
//! let target = Arc::new(Image2D::from_fn(200, 200, |y, x| {
//!     pattern(y, x.saturating_sub(1))
//! }));
//!
//! let mesh = Mesh::grid(20.0, 20.0, 179.0, 179.0, 8, 8);
//! let dic = GlobalDic::new(reference, target, mesh, GlobalPlan::default())?;
//! let mut pois = grid_poi_2d(40.0, 160.0, 20.0, 40.0, 160.0, 20.0);
//! let report = dic.solve(&mut pois)?;
//! assert!(report.points > 0);
//! println!("{} pixels, {} iterations", report.pixels, report.iterations);
//! # Ok(())
//! # }
//! ```

#![deny(missing_docs)]
#![forbid(unsafe_code)]

pub mod compare;
pub mod mesh;
pub mod solver;

pub use compare::{compare, FieldComparison, StrainComparison};
pub use mesh::{Element, Mesh};
pub use solver::{GlobalDic, GlobalPlan, GlobalReport};
