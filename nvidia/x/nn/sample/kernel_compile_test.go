package sample_test

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	nnsample "github.com/tmc/lib/nvidia/x/nn/sample"
)

// TestTemplateCompiles runs the embedded kernel through nvrtc, so that a
// syntax or type error is reported without a device. The package's value-level
// coverage, which compares GPU argmax against SampleArgmaxCPU, needs one.
func TestTemplateCompiles(t *testing.T) {
	major, minor := cudatest.RequireNVRTC(t)
	if _, err := cudatest.CompileSource(nnsample.ArgmaxKernelTemplate, major, minor); err != nil {
		t.Fatalf("ArgmaxKernelTemplate does not compile: %v", err)
	}
	for _, cfg := range []nnsample.ArgmaxConfig{{Fault: true}, {Rows: 7}, {Rows: 7, Fault: true}, {Fault: true, FaultSite: 9}, {Rows: 7, Fault: true, FaultSite: 9}} {
		if _, err := cudatest.CompileSource(argmaxSource(t, cfg), major, minor); err != nil {
			t.Fatalf("ArgmaxSource(%+v) does not compile: %v", cfg, err)
		}
	}
}
