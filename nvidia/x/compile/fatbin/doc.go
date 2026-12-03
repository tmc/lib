// Package fatbin packs and unpacks CUDA fatbinary containers via libnvfatbin
// and loads ahead-of-time precompiled fatbinaries with runtime NVRTC fallback.
//
// Generate a precompiled [Module] binding with:
//
//	//go:generate go run github.com/tmc/lib/nvidia/x/cmd/cudabin precompile softmax.cu
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package fatbin
