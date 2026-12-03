// Package overview summarizes and compares GPU kernel pprof profiles against
// regex op-classification rules and renders self-contained, zero-CDN HTML
// overview reports with inline SVG breakdowns, per-op delta bars, staging
// memcpy callouts, top kernel tables, and SHA-256 provenance footers.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package overview
