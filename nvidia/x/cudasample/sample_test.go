package cudasample_test

import (
	"crypto/sha256"
	"encoding/hex"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudakernel"
	"github.com/tmc/lib/nvidia/x/cudasample"
)

func TestArgmaxTemplate(t *testing.T) {
	tmpl := cudasample.ArgmaxKernelTemplate
	if !strings.Contains(tmpl, "ArgmaxLogits") {
		t.Error("expected ArgmaxLogits in template")
	}
}

// argmaxTemplateSHA256 is the digest of ArgmaxKernelTemplate before
// ArgmaxConfig existed. The zero config must keep generating that source.
const argmaxTemplateSHA256 = "654e2d680e74752675be27dcb6d59eb3be5d277c9492c3d50212814052a30cdd"

func TestArgmaxSourceOff(t *testing.T) {
	src := cudasample.ArgmaxSource(cudasample.ArgmaxConfig{})
	sum := sha256.Sum256([]byte(src))
	if got := hex.EncodeToString(sum[:]); got != argmaxTemplateSHA256 {
		t.Errorf("ArgmaxSource(ArgmaxConfig{}) sha256 = %s, want %s", got, argmaxTemplateSHA256)
	}
	if src != cudasample.ArgmaxKernelTemplate {
		t.Error("ArgmaxSource(ArgmaxConfig{}) differs from ArgmaxKernelTemplate")
	}
}

func TestArgmaxSourceFault(t *testing.T) {
	src := cudasample.ArgmaxSource(cudasample.ArgmaxConfig{Fault: true})
	for _, want := range []string{
		cudakernel.FaultSource,
		"int vocab_size,\n    int* __restrict__ fault\n) {",
		"cudakernel_fault(fault, CUDAKERNEL_FAULT_NON_FINITE);",
		"*bad |= !isfinite(v);",
	} {
		if !strings.Contains(src, want) {
			t.Errorf("Fault source lacks %q", want)
		}
	}
	if n := strings.Count(src, "&best, &idx, &bad);"); n != 5 {
		t.Errorf("Fault source passes bad to %d argmax_take calls, want 5", n)
	}
}

func TestSampleArgmaxCPU(t *testing.T) {
	tests := []struct {
		name   string
		logits []float32
		want   int32
	}{
		{"finite", []float32{-1, .5, 3.2, 1.1}, 2},
		{"leading_nan", []float32{float32(math.NaN()), 4, 3}, 1},
		{"below_old_sentinel", []float32{-2e20, -3e20}, 0},
		{"all_nan", []float32{float32(math.NaN())}, -1},
		{"all_negative_infinity", []float32{float32(math.Inf(-1))}, -1},
		{"empty", nil, -1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := cudasample.SampleArgmaxCPU(tt.logits); got != tt.want {
				t.Fatalf("got %d want %d", got, tt.want)
			}
		})
	}
}
