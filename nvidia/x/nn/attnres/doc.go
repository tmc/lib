// Package attnres implements attention over residual sources on the host and CUDA.
// Each query scores the RMS-normalized sources for a token. A softmax
// across sources supplies the weights for mixing those same normalized rows.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package attnres
