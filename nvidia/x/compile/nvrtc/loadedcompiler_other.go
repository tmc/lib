//go:build !linux

package nvrtc

import "runtime"

// mappedCompiler reports proofNone: there is no mapping table to tie a file
// to the loaded compiler. Compilation may proceed, but callers must not use
// the resulting output as a qualified compiler-cache hit.
func mappedCompiler(name string) (boundMapping, error) {
	return boundMapping{reason: "no mapping table on " + runtime.GOOS}, nil
}
