//go:build !tpu

package main

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
)

// servePDLKernels lists the serve.cu entry points written for programmatic
// dependent launch: each executes SERVE_PDL_WAIT() on every path, before
// its first global store and before it reads an earlier kernel's output,
// and reads that output through no read-only promise (see the SERVE_PDL_*,
// SERVE_RESTRICT and SERVE_LDG macros in serve.cu). A step with serve.pdl launches
// exactly these kernels with programmatic stream serialization. It launches
// the others in the ordinary way, among them ServeEmbed, whose predecessor
// is the host's copy of the step's inputs, and the cuBLASLt and sampling
// kernels, which do not wait.
var servePDLKernels = []string{
	"ServeRMSNorm",
	"ServeRMSNormFP8",
	"ServeRoPEStore",
	"ServeAttention4",
	"ServeAttention8",
	"ServeAttentionCombine",
	"ServePrefillAttention",
	"ServePrefillAttention128",
	"ServeQuantRowsBF16ToFP8",
	"ServeSwiGLU",
	"ServeSwiGLUFP8",
	"ServeScaleLogitsFP8",
	"ServeArgmax",
}

// servePDLDefine compiles the SERVE_PDL_* macros in serve.cu.
const servePDLDefine = "SERVE_ENABLE_PDL=1"

// servePDLKernelOptions returns the NVRTC options for serve.cu with
// programmatic dependent launch compiled in and IKET compiled out.
func servePDLKernelOptions(arch nvrtc.Option) []nvrtc.Option {
	return append(serveKernelOptions(arch, true), nvrtc.WithDefines(servePDLDefine))
}

// checkServePDL reports why a step on a device of compute capability
// major.minor cannot launch with programmatic dependent launch, or nil.
// instrumented reports whether the step compiles IKET into its kernels:
// IKET stamps a kernel's start before its wait, and the two builds are not
// combined.
func checkServePDL(major, minor int, instrumented bool) error {
	if major < 9 {
		return fmt.Errorf("serve.pdl needs compute capability 9.0 or later, device is %d.%d", major, minor)
	}
	if instrumented {
		return errors.New("serve.pdl does not combine with IKET tracing")
	}
	return nil
}
