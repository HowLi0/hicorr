//! The frame type, and the storage that recycles itself.

use std::sync::Arc;

use crate::pool::PoolInner;

/// How the bytes of a frame are laid out.
///
/// Deliberately a closed enum rather than a string: the correlation pipeline
/// consumes one grey plane, so the interesting question about a format is
/// always "what has to happen before it is a grey plane", and that is a
/// question with a finite set of answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// One byte per pixel, no colour.
    Mono8,
    /// Two bytes per pixel, little-endian.  What a machine-vision camera
    /// delivers when 8 bits of dynamic range are not enough.
    Mono16,
    /// Three bytes per pixel, red first.
    Rgb8,
    /// Bayer mosaic, red in the top-left corner of each 2x2 block.
    BayerRg8,
    /// Bayer mosaic, green in the top-left corner.
    BayerGr8,
    /// Bayer mosaic, green in the second pixel of the top row.
    BayerGb8,
    /// Bayer mosaic, blue in the top-left corner.
    BayerBg8,
}

impl PixelFormat {
    /// Bytes one pixel occupies.
    pub fn bytes_per_pixel(self) -> usize {
        match self {
            PixelFormat::Mono16 => 2,
            PixelFormat::Rgb8 => 3,
            PixelFormat::Mono8
            | PixelFormat::BayerRg8
            | PixelFormat::BayerGr8
            | PixelFormat::BayerGb8
            | PixelFormat::BayerBg8 => 1,
        }
    }

    /// Whether the pixels need demosaicing before they are grey.
    pub fn is_bayer(self) -> bool {
        matches!(
            self,
            PixelFormat::BayerRg8
                | PixelFormat::BayerGr8
                | PixelFormat::BayerGb8
                | PixelFormat::BayerBg8
        )
    }

    /// Whether the format is already a single grey plane.
    ///
    /// `Mono16` counts: it is grey, just wider than a byte, so it needs scaling
    /// rather than colour conversion.
    pub fn is_mono(self) -> bool {
        matches!(self, PixelFormat::Mono8 | PixelFormat::Mono16)
    }
}

/// Everything about a frame except its pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameMeta {
    /// Monotonic index assigned by the source.
    ///
    /// Gaps are the first thing to look at when a live view stutters, which is
    /// why the source assigns it rather than the consumer: only the source
    /// knows which frames it never delivered.
    pub index: u64,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Bytes per row.
    ///
    /// Cameras pad rows to an alignment, so this is not
    /// `width * bytes_per_pixel` and the two must not be conflated: treating a
    /// padded frame as packed shears the image by a fraction of a pixel per
    /// row, which is exactly the kind of error that reads as "the algorithm is
    /// slightly wrong".
    pub stride: usize,
    /// How the pixels are laid out.
    pub format: PixelFormat,
    /// The device's own timestamp, in nanoseconds, when it has a clock.
    ///
    /// Kept separate from [`FrameMeta::host`] rather than reconciled with it:
    /// the difference between the two is the transport latency, and that is a
    /// number worth being able to see.
    pub device_ns: Option<u64>,
    /// When the host received the frame.
    pub host: std::time::Instant,
    /// Frames the device reports it lost before this one.
    pub device_dropped: u32,
}

impl FrameMeta {
    /// Bytes the whole frame occupies, padding included.
    pub fn bytes(&self) -> usize {
        self.stride * self.height as usize
    }

    /// Bytes one row of actual pixels occupies, padding excluded.
    pub fn pixel_bytes(&self) -> usize {
        self.width as usize * self.format.bytes_per_pixel()
    }
}

/// The buffer behind a [`Frame`], which hands itself back to its pool on drop.
pub(crate) struct FrameStorage {
    /// `None` only while `Drop` runs, which takes the buffer out to return it.
    data: Option<Vec<u8>>,
    pool: Arc<PoolInner>,
}

impl Drop for FrameStorage {
    fn drop(&mut self) {
        if let Some(data) = self.data.take() {
            self.pool.recycle(data);
        }
    }
}

/// A captured frame.
///
/// Cloning is cheap and shares the pixels rather than copying them, so the same
/// frame can be on its way to the display, to the GPU and to the correlator at
/// once.  The buffer returns to the pool when the last clone is dropped, and
/// that is what keeps the capture path allocation-free once the pool is warm.
pub struct Frame {
    storage: Arc<FrameStorage>,
    /// Geometry and timing for these pixels.
    pub meta: FrameMeta,
}

impl Frame {
    pub(crate) fn from_buffer(data: Vec<u8>, pool: Arc<PoolInner>, meta: FrameMeta) -> Self {
        Self {
            storage: Arc::new(FrameStorage {
                data: Some(data),
                pool,
            }),
            meta,
        }
    }

    /// The pixels.
    pub fn bytes(&self) -> &[u8] {
        self.storage.data.as_deref().unwrap_or(&[])
    }

    /// The pixels, writable, but only while this is the only reference to them.
    ///
    /// A source holds the only reference between acquiring a buffer and handing
    /// the frame to a sink, which is exactly the window in which it needs to
    /// write.  After that the same bytes may be on their way to the display and
    /// to the GPU simultaneously, and handing out `&mut` then would be the bug
    /// this signature exists to make impossible.  `None` therefore means "stop
    /// and look at who else has this frame", not "try again later".
    pub fn bytes_mut(&mut self) -> Option<&mut [u8]> {
        Arc::get_mut(&mut self.storage)?.data.as_deref_mut()
    }

    /// One row of pixels, padding excluded.
    ///
    /// Returns an empty slice rather than panicking if `y` is past the end, so
    /// a partially filled frame degrades to a blank row instead of taking the
    /// acquisition thread down.
    pub fn row(&self, y: u32) -> &[u8] {
        let start = y as usize * self.meta.stride;
        let end = start + self.meta.pixel_bytes();
        self.bytes().get(start..end).unwrap_or(&[])
    }

    /// Bytes in the buffer, padding included.
    pub fn len(&self) -> usize {
        self.bytes().len()
    }

    /// Whether the buffer is empty, which for a real frame means "something is
    /// wrong" rather than "no data".
    pub fn is_empty(&self) -> bool {
        self.bytes().is_empty()
    }

    /// How many references share these pixels, this one included.
    pub fn refs(&self) -> usize {
        Arc::strong_count(&self.storage)
    }
}

impl Clone for Frame {
    fn clone(&self) -> Self {
        Self {
            storage: Arc::clone(&self.storage),
            meta: self.meta,
        }
    }
}

impl std::fmt::Debug for Frame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Frame")
            .field("index", &self.meta.index)
            .field("width", &self.meta.width)
            .field("height", &self.meta.height)
            .field("stride", &self.meta.stride)
            .field("format", &self.meta.format)
            .field("bytes", &self.len())
            .field("refs", &self.refs())
            .finish()
    }
}
