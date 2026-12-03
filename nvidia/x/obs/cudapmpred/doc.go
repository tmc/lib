// Package cudapmpred provides SASS pm_pred per-instruction event counting
// and PTX %pm0..%pm7 baseline counter auditing for NVIDIA sm_121a (GB10).
//
// On sm_121a, bits [103:102] of the 128-bit instruction encoding select
// hardware performance monitor event triggers (PMN, PM1, PM2, PM3).
// This enables zero-trampoline per-instruction event counting directly
// inside executing kernels without code caves or branch trampolines.
//
// Baseline counters are read using PTX %pm0..%pm7 and pmevent instructions,
// which lower to CS2R.32 and PMTRIG in SASS.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package cudapmpred
