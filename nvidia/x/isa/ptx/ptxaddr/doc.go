// Package ptxaddr reports local PTX address hazards for review.
//
// Check reports possible 32-bit truncation in global addresses and
// unproved 16-byte alignment. CheckStride reports 16-byte accesses whose
// alignment depends on a runtime stride. CheckExtent reports loads whose
// column index is not compared with its row width, and ctaid-scaled
// stores guarded only by tile constants.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package ptxaddr
