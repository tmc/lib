// Package cuptipmsampling provides CUPTI Performance Monitor (PM) sampling for NVIDIA GPUs.
//
// PM sampling periodically samples hardware performance counters across the whole
// GPU device into a hardware buffer at fixed time or cycle intervals.
//
// Samples are device-wide aggregate measurements over distinct time spans,
// not per-kernel or per-thread measurements. They must not be attributed to a
// specific kernel launch without explicit timestamp or interval correlation.
//
// CounterAvailability queries the hardware counter availability image for a device.
// NewSession configures and enables PM sampling on a GPU device, managing the
// lifecycle of periodic hardware counter sampling, decoding hardware buffers into
// counter data images, and querying per-sample timestamp bounds.
//
// NewHostConfig schedules metric names for a chip (see ChipName) into the
// configuration image a Session needs, and evaluates decoded counter data into
// metric values. It uses a PM sampling host object; a Range Profiler plan is
// not a substitute. NewCollector combines the two: it samples at a fixed GPU
// time interval and evaluates every completed sample into a Sample. Its counter
// data image must hold the whole run (ErrImageFull), since GB10 decodes a
// reinitialized image without timestamps, and Drain must empty the hardware
// buffer before it fills (ErrOverflow). Timestamp reads the clock of Sample timestamps, so host-side
// events can be aligned with samples.
//
// Range, PM sampling, and SASS metric sessions share a process-local device
// lease. This library policy avoids competing measurements and instrumentation;
// it is not a claim that all native profiler pairs are incompatible. Activity
// tracing is not excluded. Callers still coordinate PC sampling, raw CUPTI
// bindings, other libraries, and other processes when measurement integrity
// requires isolation. CheckNsightPerfCoexistence inspects the global and
// user-local ($XDG_RUNTIME_DIR) nvidia-nsight-perf runtime directories for an
// active router.observer socket and fails with ErrCountersOwnedByNsightPerf
// before invoking CUPTI hardware counter APIs. Native errors remain
// authoritative for other external conflicts. Close must succeed before
// dropping a session or destroying its context. Native cleanup failures retain
// the lease and resources for an explicit retry.
//
// Collection is restricted to Linux amd64/arm64 and qualified CUPTI versions
// (24, 26, 28, 130001, 130101, 130200, 130202, 130301, 130400, 130500).
// A later release of the same CUDA major uses the newest of those layouts at
// or below it; a new major or an older release is refused.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cuptipmsampling
