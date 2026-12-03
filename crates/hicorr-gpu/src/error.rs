//! Why a GPU call could not be served.
//!
//! Every variant here is *recoverable by the caller* in the sense that matters
//! for this crate: the CPU path can always do the same work. That is why
//! [`GpuError::Unavailable`] exists as a distinct, unremarkable variant rather
//! than being folded into a generic I/O error -- "there is no GPU on this
//! machine" is an expected outcome, not a fault, and callers are meant to
//! branch on it and carry on.

use thiserror::Error;

/// Something went wrong on the way to, or on, the device.
#[derive(Debug, Error)]
pub enum GpuError {
    /// No usable CUDA device. Either the driver is absent, the CUDA libraries
    /// could not be loaded, or `cudaGetDeviceCount` returned zero.
    ///
    /// Callers should fall back to the CPU path. This is not a bug report.
    #[error("no usable CUDA device: {0}")]
    Unavailable(String),

    /// The driver or runtime rejected a call.
    #[error("CUDA error in {context}: {source}")]
    Driver {
        /// Which operation failed.
        context: &'static str,
        /// The underlying driver error.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    /// NVRTC refused to compile one of the bundled kernels.
    ///
    /// The kernel sources are compiled at run time, so this is reachable
    /// without any build step having failed -- a driver older than the PTX
    /// target, for instance.
    #[error("failed to compile kernel {kernel}: {message}")]
    Compile {
        /// The kernel whose compilation failed.
        kernel: &'static str,
        /// NVRTC's diagnostic, verbatim.
        message: String,
    },

    /// A kernel was launched but no device symbol of that name exists.
    #[error("kernel {0} is not present in the compiled module")]
    MissingKernel(&'static str),

    /// A buffer or launch configuration is internally inconsistent.
    #[error("invalid argument: {0}")]
    Invalid(String),
}

impl GpuError {
    /// Build a [`GpuError::Driver`] without naming the concrete error type at
    /// the call site.
    pub(crate) fn driver(
        context: &'static str,
        source: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        GpuError::Driver {
            context,
            source: Box::new(source),
        }
    }

    /// True when the caller should retry the same work on the CPU.
    ///
    /// Only [`GpuError::Unavailable`] is in this class. A driver error mid-run
    /// usually means the device was lost or the arguments were wrong, and
    /// silently recomputing on the CPU would hide that.
    pub fn is_unavailable(&self) -> bool {
        matches!(self, GpuError::Unavailable(_))
    }
}

/// The result of a fallible GPU operation.
pub type Result<T> = std::result::Result<T, GpuError>;

/// So that a device call can be used with `?` inside a function returning
/// [`CorrError`](hicorr_core::error::CorrError).
///
/// [`GpuError::Unavailable`] keeps its structure, as
/// [`CorrError::Unavailable`](hicorr_core::error::CorrError::Unavailable) --
/// that is the one failure a caller can act on, and a caller that has to
/// *branch* on availability cannot be asked to match on message text. Every
/// other variant collapses into `CorrError::Other`, keeping the display text,
/// because a device that failed mid-run is a fault rather than an alternative
/// to route around.
impl From<GpuError> for hicorr_core::error::CorrError {
    fn from(e: GpuError) -> Self {
        use hicorr_core::error::CorrError;
        match e {
            GpuError::Unavailable(_) => CorrError::Unavailable(e.to_string()),
            _ => CorrError::Other(e.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hicorr_core::error::CorrError;

    /// The conversion must keep "no device" distinguishable, and must not let
    /// anything else claim to be it.
    ///
    /// Both halves matter.  A caller's whole reason for branching is to retry
    /// on the CPU, so a real fault that arrived as `Unavailable` would be
    /// silently swallowed by a fallback that cannot help; and an `Unavailable`
    /// that arrived as `Other` would leave the fallback unreachable, which is
    /// the state this test was written to end.
    #[test]
    fn only_unavailable_survives_the_conversion_as_unavailable() {
        let unavailable = GpuError::Unavailable("no CUDA device here".into());
        let converted: CorrError = unavailable.into();
        assert!(converted.is_unavailable(), "{converted}");
        assert!(converted.to_string().contains("no CUDA device here"));

        let faults = [
            GpuError::Invalid("a 3 by 4 subset is not square".into()),
            GpuError::driver("upload ref image", std::io::Error::other("out of memory")),
        ];
        for fault in faults {
            let converted: CorrError = fault.into();
            assert!(
                !converted.is_unavailable(),
                "a mid-run fault must not look like a missing device: {converted}"
            );
        }
    }
}
