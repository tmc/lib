//go:build !tpu

package main

import (
	"fmt"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/spanschema"
)

// TestServeKernelRole checks that every op of a hand-written step, BF16 and
// FP8, prefill and decode, has a registered kernel.role.
func TestServeKernelRole(t *testing.T) {
	cfg := ModelConfig{HiddenSize: 2048, IntermediateSize: 8192, NumHiddenLayers: 2, NumAttentionHeads: 32, NumKeyValueHeads: 8, VocabSize: 128256}
	roles := spanschema.KernelRoles()
	for _, fp8 := range []bool{false, true} {
		for _, sh := range []serveShape{{rows: 1, outputs: 1, singles: 1}, {rows: 64, outputs: 1, tiles: true}} {
			t.Run(fmt.Sprintf("fp8=%v/rows=%d", fp8, sh.rows), func(t *testing.T) {
				s := &serveStep{serveShared: serveShared{cfg: cfg}, fp8: fp8, scaleLogits: fp8}
				for _, op := range s.expectedStepOps(sh) {
					if r := serveKernelRole(op.opName); !slices.Contains(roles, r) {
						t.Errorf("op %s: role %q is not a registered kernel.role", op.opName, r)
					}
				}
			})
		}
	}
	if r := serveKernelRole("bogus_op"); r != "" {
		t.Errorf("unknown op: role %q, want none", r)
	}
}
