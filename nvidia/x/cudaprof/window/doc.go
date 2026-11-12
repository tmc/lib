// Package window names intervals of a cudaprof capture and selects the
// device records inside them.
//
// A whole capture mixes the work being measured with startup, compilation,
// graph capture and warm-up. A [Window] is a named half-open interval
// [Start, End) on the capture's device clock that cuts one of them out.
// Windows come from three places:
//
//   - a cudaProfilerStart/cudaProfilerStop pair ([FromPairs]), when the
//     capture was made with --capture-range=cudaProfilerApi;
//   - an NVTX range ([FromRanges]), which carries its own name;
//   - a file of timestamps written by a controller ([Parse]), for a target
//     that cannot be instrumented.
//
// [Set.Select] picks windows by name. A name that occurs more than once, such
// as an NVTX range pushed on every decode step, selects every occurrence, and
// the [Selection] is their union. [Selection.Activities] returns the device
// records that lie entirely inside one selected interval and counts the ones
// that cross an edge: a straddler is in no window, the rule cudaprof applies
// to a capture-range phase.
//
// Windows are host statements about device time. An NVTX range or a profiler
// stop closes when the host makes the call, not when queued device work
// finishes, so synchronize the stream before closing a window. A supplied
// timestamp is comparable to device records only when the capture's clocks
// are unified (capability clocks_unified, cupti_clock "monotonic").
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package window
