// Package cudas2r provides a telemetry oracle for NVIDIA SASS special registers
// (SR 0..255) accessible via S2R, CS2R, and S2UR instructions on sm_121a (GB10).
//
// Special registers expose hardware state, timers, thread/block identifiers,
// performance counters, memory bounds, and fault status. This package audits
// the mapping from PTX special registers to SASS SR indices and classifies
// each index according to measured hardware readability, hardware pending status,
// or hardware refusal under gpu-lock on GB10.
package cudas2r
