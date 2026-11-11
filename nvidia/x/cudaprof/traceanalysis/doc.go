// Package traceanalysis provides versioned native trace summaries and named
// queries over one bounded decoded capture. Summaries retain raw source identity,
// missing evidence and independent qualification gates. They do not establish
// request latency, residency or slowdown causality.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package traceanalysis
