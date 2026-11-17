// Package lineinfo attributes PTX and SASS instructions back to host and CUDA
// source lines, wraps cuobjdump/nvdisasm extraction, and inspects compiled
// kernel resource provenance.
package lineinfo

//go:generate go run testdata/gen.go
