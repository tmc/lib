//go:build llamaaot

package main

import "github.com/tmc/lib/nvidia/x/cudaprecompiled"

// serveImage returns the precompiled serve.cu for serveKernelOptions with
// the same disableIKET.
func serveImage(disableIKET bool) *cudaprecompiled.Module {
	if disableIKET {
		return serveAOT
	}
	return serveIKETAOT
}
