// Package fatbin packs and unpacks CUDA fatbinary containers via libnvfatbin
// and loads ahead-of-time precompiled fatbinaries with runtime NVRTC fallback.
//
// Generate a precompiled [Module] binding with:
//
//	//go:generate go run github.com/tmc/lib/nvidia/x/cmd/cudabin precompile softmax.cu
package fatbin
