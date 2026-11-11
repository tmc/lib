// Package stack retains bounded, explicit language stack attribution.
// Frames are stored leaf first. References identify CUPTI external IDs, not
// timestamps; scope_entry attribution must not be interpreted as submission.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package stack
