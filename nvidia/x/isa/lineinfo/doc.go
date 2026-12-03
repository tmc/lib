// Package lineinfo attributes PTX and SASS instructions back to host and CUDA
// source lines, wraps cuobjdump/nvdisasm extraction, and inspects compiled
// kernel resource provenance.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package lineinfo

//go:generate go run testdata/gen.go
