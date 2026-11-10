//go:build faultbench && llamaaot

package main

// A precompiled serve.cu image has no hold, so a faultbench build must
// compile serve.cu with NVRTC.
var _ = faultbenchCannotUseLlamaaot
