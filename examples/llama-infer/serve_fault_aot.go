//go:build faultbench && llamaaot

//hostgate:refuse

package main

// A precompiled serve.cu image has no hold, so a faultbench build must
// compile serve.cu with NVRTC.
var _ = faultbenchCannotUseLlamaaot
