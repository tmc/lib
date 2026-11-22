// Package attnres implements attention over residual sources on the host and CUDA.
// Each query scores the RMS-normalized sources for a token. A softmax
// across sources supplies the weights for mixing those same normalized rows.
package attnres
