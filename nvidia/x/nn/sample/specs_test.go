package sample

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func TestSampleKernelSpecs(t *testing.T) {
	spec, ok := kernel.LookupSpec("sample/argmax")
	if !ok {
		t.Fatal("sample/argmax not registered")
	}
	src, err := spec.Source(nil)
	if err != nil || src != ArgmaxKernelTemplate {
		t.Fatalf("sample/argmax source mismatch: err=%v", err)
	}
	out, err := spec.Reference(nil, []float64{-1.0, 3.5, 2.0})
	if err != nil || len(out) != 1 || out[0] != 1 {
		t.Fatalf("sample/argmax reference = %v, %v; want [1]", out, err)
	}
}
