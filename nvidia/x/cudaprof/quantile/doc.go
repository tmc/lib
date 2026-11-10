// Package quantile computes percentiles of sorted samples the one way
// cudaprof reports them: by nearest rank, without interpolation, so every
// reported value is one the sample holds.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package quantile
