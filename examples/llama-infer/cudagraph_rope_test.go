//go:build !darwin && !tpu

package main

import (
	"regexp"
	"strings"
	"testing"

	cudaattn "github.com/tmc/lib/nvidia/x/nn/attn"
)

// TestDecodeGraphRoPEMatchesForward checks that the decode graph's RoPE
// helpers, and cudaattn's that the paged KV store rotates with, are
// forward.cu's, character for character. A graph replay, a paged step and an
// eager step then rotate by the same values, which
// TestDecodeGraphZeroUpdateReplay relies on to compare their logits exactly.
func TestDecodeGraphRoPEMatchesForward(t *testing.T) {
	for _, name := range []string{"rope_turns", "sincos_2pi"} {
		re := regexp.MustCompile(`(?s)__device__ __forceinline__ [a-z]+ ` + name + `\(.*?\n}\n`)
		def := re.FindString(ForwardKernelsCUDA)
		if def == "" {
			t.Fatalf("forward.cu: no definition of %s", name)
		}
		if !strings.Contains(decodeGraphDevicePosKernelsCUDA, def) {
			t.Errorf("decodeGraphDevicePosKernelsCUDA lacks forward.cu's %s:\n%s", name, def)
		}
		if !strings.Contains(cudaattn.RoPEAngleSource, def) {
			t.Errorf("cudaattn.RoPEAngleSource lacks forward.cu's %s:\n%s", name, def)
		}
	}
	if !strings.Contains(decodeGraphDevicePosKernelsCUDA, "sincos_2pi(rope_turns(float(pos), freq), &sin_val, &cos_val);") {
		t.Error("ApplyRoPEDevicePos does not compute its angles with sincos_2pi(rope_turns(...))")
	}
}
