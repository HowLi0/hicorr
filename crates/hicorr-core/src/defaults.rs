//! Solver defaults shared by every implementation of a given algorithm.
//!
//! These live here rather than beside the algorithm because the same algorithm
//! now has more than one implementation. `hicorr-dic` runs IC-GN on the CPU and
//! `hicorr-gpu` runs the identical iteration on a device, and a caller who
//! configures neither should get the same answer from either. When the two
//! crates each owned their own literal, they drifted -- the CPU stopped at
//! `1e-4` and the device at `1e-3` -- and the symptom was that the device
//! "converged a iteration early" on 87% of a POI grid, which reads like a
//! numerical bug in the device and is really just two different questions being
//! asked.
//!
//! One definition, two consumers, no drift.

/// Convergence criterion for the IC-GN iteration: stop once the norm of the
/// deformation increment falls below this.
///
/// The unit is pixels, and the norm is weighted by the subset radii (see
/// `dp_norm` in the IC-GN loops), so the value means the same thing at every
/// subset size. `1e-4` is the original implementation's default and is two orders of magnitude
/// below the noise floor of a 25x25 subset, which is why it costs an extra
/// iteration and buys nothing observable -- but matching it is what makes a
/// comparison against the original implementation meaningful.
pub const ICGN_CONVERGENCE: f32 = 1e-4;

/// Iteration cap for the IC-GN loop, applied regardless of convergence.
pub const ICGN_MAX_ITERATIONS: i32 = 20;

/// Convergence criterion for the IC-LM iteration.
pub const ICLM_CONVERGENCE: f32 = 1e-4;

/// Iteration cap for the IC-LM loop.
pub const ICLM_MAX_ITERATIONS: i32 = 20;

/// Convergence criterion for the Newton-Raphson iteration.
pub const NR_CONVERGENCE: f32 = 1e-4;

/// Iteration cap for the Newton-Raphson loop.
pub const NR_MAX_ITERATIONS: i32 = 20;
