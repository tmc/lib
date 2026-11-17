//go:build !linux

package cuptix

// bindNVPerf does nothing: collection is restricted to Linux.
func bindNVPerf() error { return nil }

// loadedLibraries cannot read the mapped files here.
func loadedLibraries() (cupti, nvperf string) { return "", "" }
