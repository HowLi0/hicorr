//! Device selection, one-time initialisation, and the kernel cache.
//!
//! # Why the device is a process-wide singleton
//!
//! Creating a CUDA context costs tens of milliseconds and several hundred
//! megabytes of device memory, and a context is tied to the thread that made it
//! current. A library that created one per call would spend all of its time in
//! `cuCtxCreate` and would exhaust device memory the moment a caller
//! parallelised across threads.
//!
//! So the context is created once, lazily, behind a [`OnceLock`], and shared by
//! every caller through an `Arc`. cudarc's streams carry their own
//! synchronisation, which is what makes the shared handle safe to hand out.
//!
//! # Why initialisation failure is cached
//!
//! If the first attempt to open a device fails -- no driver, no hardware, a
//! container without `/dev/nvidia*` -- then every later attempt will fail the
//! same way. Retrying the driver on every call would put a failing `dlopen` on
//! the hot path of a CPU fallback that is supposed to be unaffected. The
//! failure is therefore recorded and returned immediately.

use std::sync::{Arc, OnceLock};

use crate::error::{GpuError, Result};

/// What the device says about itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    /// Marketing name, e.g. `NVIDIA GeForce RTX 4070 Laptop GPU`.
    pub name: String,
    /// Compute capability, major then minor. `(8, 9)` is Ada Lovelace.
    pub compute_capability: (i32, i32),
    /// Total device memory in bytes.
    pub total_memory: usize,
    /// Number of streaming multiprocessors.
    pub multiprocessors: i32,
}

impl DeviceInfo {
    /// A one-line summary for logs and the CLI.
    pub fn summary(&self) -> String {
        format!(
            "{} (sm_{}{}, {:.1} GiB, {} SMs)",
            self.name,
            self.compute_capability.0,
            self.compute_capability.1,
            self.total_memory as f64 / (1024.0 * 1024.0 * 1024.0),
            self.multiprocessors
        )
    }
}

/// The whole device-side state this crate owns.
///
/// Held behind an `Arc` and reached through [`GpuDevice::get`]. Nothing else in
/// the crate creates a context.
#[cfg(feature = "cuda")]
pub struct GpuDevice {
    ctx: Arc<cudarc::driver::CudaContext>,
    stream: Arc<cudarc::driver::CudaStream>,
    info: DeviceInfo,
    /// Compiled modules, keyed by the name passed to [`GpuDevice::module`].
    modules: std::sync::Mutex<std::collections::HashMap<&'static str, Arc<Kernels>>>,
}

/// A compiled module plus its resolved entry points.
#[cfg(feature = "cuda")]
pub(crate) struct Kernels {
    functions: std::collections::HashMap<&'static str, cudarc::driver::CudaFunction>,
}

#[cfg(feature = "cuda")]
impl Kernels {
    /// Look up an entry point, or report that the source did not define it.
    pub(crate) fn function(&self, name: &'static str) -> Result<&cudarc::driver::CudaFunction> {
        self.functions
            .get(name)
            .ok_or(GpuError::MissingKernel(name))
    }
}

#[cfg(feature = "cuda")]
static DEVICE: OnceLock<std::result::Result<Arc<GpuDevice>, String>> = OnceLock::new();

#[cfg(feature = "cuda")]
impl GpuDevice {
    /// The process-wide device, initialising it on first use.
    ///
    /// Returns [`GpuError::Unavailable`] on a machine with no usable CUDA
    /// device. That is the expected outcome there, and callers should treat it
    /// as "use the CPU" rather than as a failure.
    pub fn get() -> Result<Arc<GpuDevice>> {
        match DEVICE.get_or_init(GpuDevice::open) {
            Ok(d) => Ok(Arc::clone(d)),
            Err(why) => Err(GpuError::Unavailable(why.clone())),
        }
    }

    /// True when a device is present and usable.
    ///
    /// Cheap after the first call: the answer is cached either way.
    pub fn is_available() -> bool {
        GpuDevice::get().is_ok()
    }

    fn open() -> std::result::Result<Arc<GpuDevice>, String> {
        use cudarc::driver::CudaContext;

        let count = CudaContext::device_count().map_err(|e| format!("{e}"))?;
        if count <= 0 {
            return Err("the driver reports zero CUDA devices".to_string());
        }
        let ctx = CudaContext::new(0).map_err(|e| format!("opening device 0: {e}"))?;

        // A *non-default* stream with event tracking off -- the two go together,
        // and for one reason: a CUDA graph cannot be recorded on the legacy
        // default stream.
        //
        // `cuStreamBeginCapture` on the null stream returns
        // `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`, so capturing the IC-GN
        // iteration loop -- which is where this crate's time goes, five queued
        // ops per iteration, over a fixed iteration count that makes the loop
        // statically capturable in the first place -- needs a stream from
        // `cuStreamCreate`.
        //
        // That alone is not enough, and the reason is worth stating because the
        // symptom points somewhere else entirely. `CudaContext::new_stream`
        // increments a stream counter, and cudarc reads a non-zero counter as
        // "this context is multi-stream" (`is_in_multi_stream_mode`). With event
        // tracking on -- which it is by default -- that makes
        // `is_managing_stream_synchronization` true, and from then on every
        // kernel argument's `DevicePtr::device_ptr` records a `CudaEvent` on the
        // stream and waits on the events of any buffer written elsewhere. A wait
        // on an event recorded *outside* a capture invalidates the capture, and
        // an invalidated capture poisons the stream: every later operation on it
        // fails with `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`. The symptom that
        // surfaces is a *readback* failing (`download warp`), which blames the
        // readback rather than the launch that broke the capture.
        //
        // # Safety
        //
        // `disable_event_tracking` puts cross-stream synchronisation in the
        // caller's hands, and this crate satisfies that by using exactly one
        // stream: `GpuDevice::stream` is the only stream any kernel, copy or
        // allocation in `hicorr-gpu` is given, so every operation is ordered by
        // the stream itself and there is no second stream for an event to
        // synchronise with. Anything that adds one must turn tracking back on,
        // or synchronise by hand. Note that cudarc's counter cannot tell "one
        // stream" from "one stream plus a capture stream", which is exactly the
        // gap this relies on.
        //
        // It is not a loss in the meantime: on the legacy default stream the
        // context was never in multi-stream mode, so the per-buffer events
        // cudarc allocated were already never recorded and never waited on.
        // This removes an allocation rather than a synchronisation.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx
            .new_stream()
            .map_err(|e| format!("creating a stream on device 0: {e}"))?;

        let name = ctx.name().unwrap_or_else(|_| "unknown device".to_string());
        // `compute_capability` and `total_mem` have dedicated accessors; only
        // the SM count needs the raw attribute enum.
        let compute_capability = ctx.compute_capability().unwrap_or((0, 0));
        let total_memory = ctx.total_mem().unwrap_or(0);
        let multiprocessors = ctx
            .attribute(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            )
            .unwrap_or(0);

        Ok(Arc::new(GpuDevice {
            ctx,
            stream,
            info: DeviceInfo {
                name,
                compute_capability,
                total_memory,
                multiprocessors,
            },
            modules: std::sync::Mutex::new(std::collections::HashMap::new()),
        }))
    }

    /// What the device says about itself.
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// The stream every kernel in this crate is launched on.
    pub fn stream(&self) -> &Arc<cudarc::driver::CudaStream> {
        &self.stream
    }

    /// The underlying context, for callers that need to allocate their own.
    pub fn context(&self) -> &Arc<cudarc::driver::CudaContext> {
        &self.ctx
    }

    /// Compile `source` once and cache the module under `key`.
    ///
    /// Compilation goes through NVRTC, so it happens on the first call rather
    /// than at build time. That is a deliberate trade: it costs a few
    /// milliseconds once, and it means the crate builds and links on a machine
    /// with no CUDA toolkit at all -- the device is simply unavailable there.
    pub(crate) fn module(&self, key: &'static str, source: &str) -> Result<Arc<Kernels>> {
        // Default options: the compiler may contract `a + b * c` into an FMA.
        //
        // That is the right default because the CPU's hot path does the same
        // thing deliberately -- `affine_simd` uses `_mm256_fmadd_ps` for the
        // sixteen-tap stencil -- so a device kernel that *did not* contract
        // would disagree with it by one rounding per tap. See
        // [`Self::ieee_options`] for the modules where the host does not.
        self.module_with_options(key, source, Default::default())
    }

    /// Compile with contraction disabled, for a module whose host twin does not
    /// contract.
    pub(crate) fn module_ieee(
        &self,
        key: &'static str,
        source: &str,
    ) -> Result<Arc<Kernels>> {
        self.module_with_options(key, source, Self::ieee_options())
    }

    /// The compiler options every kernel in this crate is built with.
    ///
    /// # Why this is per module rather than global
    ///
    /// Contraction is not wrong in itself -- it rounds once instead of twice and
    /// is *more* accurate. What is wrong is disagreeing with the host, and which
    /// way to disagree depends on what the host does:
    ///
    /// * `hicorr_core::interp::affine_simd` resamples with `_mm256_fmadd_ps`, so
    ///   the device must contract too. It does, by default.
    /// * `hicorr_core::interp::bspline`'s prefilter is plain Rust `a + b * c`,
    ///   which the compiler does not contract, so the device must not either.
    ///   Without this the two control nets differ by about `1e-6` of the image
    ///   range, and points whose ZNCC sits on `zncc_threshold` then flip sides --
    ///   measured at four percent of a 40 000-point stereo match.
    ///
    /// `ftz = false` and the two `prec_*` flags are the same argument for the
    /// rest of the arithmetic: denormals must not be flushed and division and
    /// square root must be correctly rounded, because `f32` in Rust does all
    /// three. The cost is a handful of extra instructions per tap.
    fn ieee_options() -> cudarc::nvrtc::CompileOptions {
        cudarc::nvrtc::CompileOptions {
            fmad: Some(false),
            ftz: Some(false),
            prec_div: Some(true),
            prec_sqrt: Some(true),
            ..Default::default()
        }
    }

    /// Compile a module with explicit options, bypassing the cache.
    ///
    /// The cache is keyed by module name, and two option sets under one name
    /// would hand the second caller the first one's binary. So this does not
    /// consult or fill the cache; it exists for a test that needs to compare two
    /// compilations of the same source.
    #[cfg(test)]
    pub(crate) fn module_uncached(
        &self,
        source: &str,
        options: cudarc::nvrtc::CompileOptions,
    ) -> Result<Arc<Kernels>> {
        let ptx =
            cudarc::nvrtc::compile_ptx_with_opts(source, options).map_err(|e| GpuError::Compile {
                kernel: "uncached",
                message: format!("{e}"),
            })?;
        let module = self
            .ctx
            .load_module(ptx)
            .map_err(|e| GpuError::driver("load_module", e))?;
        let mut functions = std::collections::HashMap::new();
        for name in declared_kernels(source) {
            let f = module
                .load_function(name)
                .map_err(|e| GpuError::driver("load_function", e))?;
            functions.insert(name, f);
        }
        Ok(Arc::new(Kernels { functions }))
    }

    /// Compile a module with explicit options.
    pub(crate) fn module_with_options(
        &self,
        key: &'static str,
        source: &str,
        options: cudarc::nvrtc::CompileOptions,
    ) -> Result<Arc<Kernels>> {
        let mut modules = self
            .modules
            .lock()
            .map_err(|_| GpuError::Invalid("the kernel cache mutex was poisoned".into()))?;
        if let Some(m) = modules.get(key) {
            return Ok(Arc::clone(m));
        }

        let ptx = cudarc::nvrtc::compile_ptx_with_opts(source, options).map_err(|e| {
            GpuError::Compile {
                kernel: key,
                message: format!("{e}"),
            }
        })?;
        let module = self
            .ctx
            .load_module(ptx)
            .map_err(|e| GpuError::driver("load_module", e))?;

        // Resolve every `extern "C" __global__` the source declares, from the
        // crate's registry of kernel names. A kernel missing from the registry
        // is not silently skipped: `every_kernel_is_registered` fails, and if
        // it somehow got past that, the first launch reports `MissingKernel`
        // rather than running on a stale function.
        let mut functions = std::collections::HashMap::new();
        for name in declared_kernels(source) {
            let f = module
                .load_function(name)
                .map_err(|e| GpuError::driver("load_function", e))?;
            functions.insert(name, f);
        }

        let kernels = Arc::new(Kernels { functions });
        modules.insert(key, Arc::clone(&kernels));
        Ok(kernels)
    }
}

/// Every `extern "C" __global__` entry point this crate ships.
///
/// # Why this is a list rather than a scan
///
/// [`Kernels`] keys its map by `&'static str`, and a name scraped out of a
/// `String` is not static. Leaking the strings to make them static would trade
/// a compile-time list for a permanent allocation per module, so the crate
/// keeps the list instead.
///
/// # The failure mode this list has
///
/// A kernel that is written and not added here compiles, uploads, and fails on
/// its first launch with [`GpuError::MissingKernel`] -- loud, but late, and
/// only on the machine that reaches that code path. That is precisely what
/// happened when the B-spline prefilter was added and only its own test
/// noticed. [`every_kernel_is_registered`] closes the gap by comparing this
/// list against the sources themselves, so forgetting an entry is a test
/// failure instead of a first-use error.
#[cfg(feature = "cuda")]
pub(crate) const KERNEL_NAMES: &[&str] = &[
    "resample_affine_batch",
    "icgn_make_grids",
    "icgn_setup",
    "icgn_step",
    "icgn_update",
    "fftcc_gather",
    "fftcc_cross",
    "fftcc_argmax",
    "epipolar_zncc",
    "resample3d_batch",
    "invert_square",
    "bspline_prefilter_x",
    "bspline_prefilter_y",
];

/// Pull the `extern "C" __global__` names out of a kernel source.
///
/// A tiny scan rather than a parser, and deliberately so: the sources are ours,
/// the pattern is fixed, and a mis-parse shows up immediately as
/// [`GpuError::MissingKernel`] on the first launch rather than as silent wrong
/// results.
#[cfg(feature = "cuda")]
fn declared_kernels(source: &str) -> Vec<&'static str> {
    let mut out = Vec::new();
    for name in KERNEL_NAMES {
        // A declaration looks like `__global__ void <name>(` with any amount of
        // whitespace between the pieces.
        let needle = format!("void {name}(");
        if source.contains(&needle) {
            out.push(*name);
        }
    }
    out
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::KERNEL_NAMES;
    use std::collections::BTreeSet;

    /// Every source this crate compiles, under the module key it is compiled
    /// as.
    ///
    /// Written out rather than derived from the constructors: a source that no
    /// constructor compiles is not a source that needs registering, and a *new*
    /// module has to be added here by hand -- which is the same act as
    /// registering it, and therefore the same moment to get it right.
    ///
    /// `RESAMPLE` appears twice on purpose: it really is compiled into both the
    /// `resample` and the `icgn` module, so it is really the same source text
    /// going through NVRTC twice. The comparison below is over a set, so the
    /// repeat costs nothing.
    fn shipped_sources() -> Vec<(&'static str, String)> {
        vec![
            ("resample", crate::kernels::RESAMPLE.to_string()),
            (
                "icgn",
                [
                    crate::kernels::RESAMPLE,
                    crate::kernels::ICGN_MAKE_GRIDS,
                    crate::kernels::ICGN_SETUP_HELPERS,
                    crate::kernels::ICGN_SETUP,
                    crate::kernels::ICGN_STEP,
                    crate::kernels::ICGN_UPDATE,
                ]
                .join("\n"),
            ),
            (
                "fftcc",
                [
                    crate::kernels::FFTCC_GATHER,
                    crate::kernels::FFTCC_CROSS,
                    crate::kernels::FFTCC_ARGMAX,
                ]
                .join("\n"),
            ),
            ("bspline_prefilter", crate::kernels::bspline_prefilter()),
            ("epipolar", crate::kernels::EPIPOLAR_ZNCC.to_string()),
            ("resample3d", crate::kernels::RESAMPLE3D.to_string()),
            ("linalg", crate::kernels::INVERT_SQUARE.to_string()),
        ]
    }

    /// Every `extern "C" __global__` a source declares, as a set.
    fn declared(source: &str, module: &str) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        // Scanned over `__global__` rather than over `void <name>(` so that a
        // `__device__` helper cannot be mistaken for an entry point.
        for (at, _) in source.match_indices("__global__") {
            let rest = &source[at + "__global__".len()..];
            let after_void = match rest.find("void") {
                Some(i) if i < 32 => &rest[i + "void".len()..],
                _ => panic!("{module}: `__global__` not followed by `void`: {rest:.60}"),
            };
            let name: String = after_void
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            assert!(
                !name.is_empty(),
                "{module}: could not read a name after `__global__ void`"
            );
            out.insert(name);
        }
        out
    }

    /// The registry and the sources must name the same set of kernels.
    ///
    /// # The two directions, and why both matter
    ///
    /// A kernel that is **declared but not registered** compiles, uploads, and
    /// then fails on its first launch with [`crate::GpuError::MissingKernel`].
    /// That is loud but late, and only on a machine that reaches that code
    /// path. This is exactly what happened when the B-spline prefilter was
    /// added: NVRTC accepted both entry points, the module loaded, and the
    /// failure surfaced as `MissingKernel` inside the prefilter's own tests --
    /// a slow way to learn about a missing line in a file the change never
    /// touched.
    ///
    /// A name that is **registered but no longer declared** is the quieter
    /// one: [`declared_kernels`] simply never reports it, so the map is short
    /// by one and nothing says so. It is also the state a rename passes
    /// through, and the stale entry would keep the *old* name looking
    /// legitimate.
    ///
    /// Set equality catches both, which is why this is not a "every declared
    /// kernel is registered" one-way check.
    #[test]
    fn every_kernel_is_registered() {
        let mut declared_names = BTreeSet::new();
        for (module, source) in shipped_sources() {
            declared_names.extend(declared(&source, module));
        }
        let registered: BTreeSet<String> = KERNEL_NAMES.iter().map(|n| n.to_string()).collect();

        let unregistered: Vec<&String> = declared_names.difference(&registered).collect();
        assert!(
            unregistered.is_empty(),
            "these kernels are declared in a shipped source but missing from \
             KERNEL_NAMES, so they would fail with MissingKernel on first \
             launch: {unregistered:?}"
        );

        let stale: Vec<&String> = registered.difference(&declared_names).collect();
        assert!(
            stale.is_empty(),
            "KERNEL_NAMES lists these, but no shipped source declares them: {stale:?}"
        );

        assert_eq!(declared_names.len(), registered.len());
    }
}

/// The stub used when the crate is built without the `cuda` feature.
///
/// It exists so that downstream code never has to be conditionally compiled:
/// `GpuDevice::get()` simply always reports `Unavailable`, and every GPU entry
/// point returns an error that the caller's fallback already handles.
#[cfg(not(feature = "cuda"))]
pub struct GpuDevice {
    _private: (),
}

#[cfg(not(feature = "cuda"))]
impl GpuDevice {
    /// Always [`GpuError::Unavailable`]: the crate was built without `cuda`.
    pub fn get() -> Result<Arc<GpuDevice>> {
        Err(GpuError::Unavailable(
            "hicorr-gpu was built without the `cuda` feature".to_string(),
        ))
    }

    /// Always `false`: the crate was built without `cuda`.
    pub fn is_available() -> bool {
        false
    }
}
