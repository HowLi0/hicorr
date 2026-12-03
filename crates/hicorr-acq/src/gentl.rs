//! The GenICam/GenTL back end.
//!
//! # Where this is going
//!
//! GenTL is the transport-layer standard under GenICam, and it is the reason
//! this crate is worth building the way it is.  A GenTL *producer* is a
//! `*.cti` file -- one per vendor, installed with the camera's driver -- that
//! exposes a C API for enumerating devices and streaming buffers.  Hikrobot,
//! Basler, Daheng and MindVision all ship one.  Speaking GenTL therefore buys
//! coverage of most of the industrial camera market with a single back end,
//! which is a far better return than writing a vendor SDK binding per brand.
//!
//! The shape of the work, in the order it has to happen:
//!
//! 1. Load a producer with `dlopen`/`LoadLibrary` and resolve the entry points
//!    (`GCGetInfo`, `TLOpen`, `TLOpenInterface`, `IFGetDeviceID`, ...).
//! 2. Enumerate devices, and read each one's `DeviceVendorName`,
//!    `DeviceModelName`, `DeviceSerialNumber`, `DeviceTLType` -- these are what
//!    fill in a [`SourceInfo`](crate::SourceInfo) so the UI can list cameras.
//! 3. Open a data stream, allocate buffers **from this crate's
//!    [`BufferPool`](crate::BufferPool)** rather than letting the producer
//!    allocate its own, and register them with `DSAnnounceBuffer`.  This is the
//!    step that decides whether the pipeline is zero-copy: a producer that
//!    allocates its own buffers forces a memcpy per frame on the way in, and a
//!    pool-owned buffer registered with the stream lets the driver DMA straight
//!    into memory the rest of the pipeline already knows about.
//! 4. Pump the producer's event queue on its own thread and turn
//!    `NewBuffer` events into [`Frame`](crate::Frame)s.
//!
//! # Why the feature is off
//!
//! Nothing above is written yet.  The feature exists so that the seam is
//! visible and so that a build without a producer installed can still link,
//! start, and say so in a sentence a user can act on.

use crate::error::{Error, Result};
use crate::source::{FrameSource, SourceInfo, SourceStats};

/// A camera reached through a GenTL producer.
///
/// Not implemented.  See the module documentation for the shape of the work.
#[derive(Debug)]
pub struct GenTlSource {
    info: SourceInfo,
}

impl GenTlSource {
    /// Open a device.
    ///
    /// `producer` is the path to a `.cti` file; `device_index` selects among
    /// the devices that producer enumerates.
    ///
    /// Always returns [`Error::Unsupported`] for now, with a message that
    /// distinguishes "this build has no GenTL support" from "the producer could
    /// not be loaded", because those need different people to do different
    /// things.
    pub fn open(producer: &std::path::Path, device_index: usize) -> Result<Self> {
        #[cfg(not(feature = "gentl"))]
        {
            let _ = (producer, device_index);
            Err(Error::Unsupported(
                "this build was compiled without the `gentl` feature, so no GenTL producer \
                 can be loaded; rebuild with `--features hicorr-acq/gentl`"
                    .to_string(),
            ))
        }
        #[cfg(feature = "gentl")]
        {
            let _ = (producer, device_index);
            Err(Error::Unsupported(
                "the `gentl` feature is enabled but the producer binding is not implemented \
                 yet"
                .to_string(),
            ))
        }
    }

    /// Whether this build can open a GenTL producer at all.
    pub fn is_supported() -> bool {
        cfg!(feature = "gentl")
    }
}

impl FrameSource for GenTlSource {
    fn info(&self) -> &SourceInfo {
        &self.info
    }

    fn start(&mut self, _sink: std::sync::Arc<dyn crate::source::FrameSink>) -> Result<()> {
        Err(Error::Unsupported(
            "GenTL capture is not implemented".to_string(),
        ))
    }

    fn stop(&mut self) -> Result<()> {
        Ok(())
    }

    fn stats(&self) -> SourceStats {
        SourceStats::default()
    }

    fn is_running(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_without_the_feature_says_which_build_this_is() {
        let err = GenTlSource::open(std::path::Path::new("producer.cti"), 0).unwrap_err();
        match err {
            Error::Unsupported(message) => {
                assert!(
                    message.contains("gentl"),
                    "the message should name the feature: {message}"
                );
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    #[test]
    fn the_feature_flag_is_reported_truthfully() {
        assert_eq!(GenTlSource::is_supported(), cfg!(feature = "gentl"));
    }
}
