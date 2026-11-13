// SPDX-License-Identifier: Apache-2.0

package cudaquant

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudakernel"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// TestNativeSwiGLUKernel runs the fused SwiGLU kernel on the device on
// [swigluExactInput] and requires its codes, scales and packed exponents
// to match [SwiGLUPerTokenQuantCPU] bit for bit, as
// TestFusedSwiGLUKernelEmulated does under the emulator.
func TestNativeSwiGLUKernel(t *testing.T) {
	r := newNativeRig(t, "CUDAQUANT_SWIGLU", "fused SwiGLU kernel against the host reference")
	cfg, gateUp := swigluExactInput()
	wantQ, wantScales, wantPacked, err := SwiGLUPerTokenQuantCPU(gateUp, cfg)
	if err != nil {
		t.Fatal(err)
	}
	src, err := FusedSwiGLUPerTokenCastSource(cfg)
	if err != nil {
		t.Fatal(err)
	}
	schema, err := cudakernel.NewSchema(
		cudakernel.Param{Name: "gate_up", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "fp8_out", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "scales_out", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "packed_ue8m0_col_major", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "tokens", Type: "s32"},
	)
	if err != nil {
		t.Fatal(err)
	}
	fn, _ := r.kernel(src, "fused_swiglu_per_token_fp8_quant", schema)
	in, err := cudamem.Alloc[float32](r.dev, len(gateUp))
	if err != nil {
		t.Fatal(err)
	}
	r.onCleanup(in.Free)
	if err := in.CopyFromHost(gateUp); err != nil {
		t.Fatal(err)
	}
	q, err := cudamem.Alloc[byte](r.dev, len(wantQ))
	if err != nil {
		t.Fatal(err)
	}
	r.onCleanup(q.Free)
	scales, err := cudamem.Alloc[float32](r.dev, len(wantScales))
	if err != nil {
		t.Fatal(err)
	}
	r.onCleanup(scales.Free)
	packed, err := cudamem.Alloc[uint32](r.dev, len(wantPacked))
	if err != nil {
		t.Fatal(err)
	}
	r.onCleanup(packed.Free)
	// Poison the outputs so a byte the kernel never writes shows up. The
	// kernel ORs exponents into the packed words after zeroing each.
	poison := make([]byte, len(wantQ))
	for i := range poison {
		poison[i] = 0x5a
	}
	if err := q.CopyFromHost(poison); err != nil {
		t.Fatal(err)
	}
	nan := make([]float32, len(wantScales))
	for i := range nan {
		nan[i] = float32(math.NaN())
	}
	if err := scales.CopyFromHost(nan); err != nil {
		t.Fatal(err)
	}
	if err := packed.CopyFromHost(make([]uint32, len(wantPacked))); err != nil {
		t.Fatal(err)
	}
	if err := cudalaunch.OwnedKernel(fn).Grid(uint32(cfg.Tokens), 1, 1).Block(32, 1, 1).On(r.stream).
		Launch(in, q, scales, packed, int32(cfg.Tokens)); err != nil {
		t.Fatal(err)
	}
	if err := r.stream.Synchronize(t.Context()); err != nil {
		t.Fatal(err)
	}
	gotQ := make([]byte, len(wantQ))
	gotScales := make([]float32, len(wantScales))
	gotPacked := make([]uint32, len(wantPacked))
	for _, err := range []error{q.CopyToHost(gotQ), scales.CopyToHost(gotScales), packed.CopyToHost(gotPacked)} {
		if err != nil {
			t.Fatal(err)
		}
	}
	for i, w := range wantQ {
		if gotQ[i] != w {
			t.Fatalf("code %d = %#02x, want %#02x", i, gotQ[i], w)
		}
	}
	for i, w := range wantScales {
		if math.Float32bits(gotScales[i]) != math.Float32bits(w) {
			t.Fatalf("scale %d = %#08x, want %#08x", i, math.Float32bits(gotScales[i]), math.Float32bits(w))
		}
	}
	for i, w := range wantPacked {
		if gotPacked[i] != w {
			t.Fatalf("packed exponents word %d = %#08x, want %#08x", i, gotPacked[i], w)
		}
	}
	t.Logf("%s: %d codes, %d scales, %d packed words match; scales %v", r.state, len(wantQ), len(wantScales), len(wantPacked), wantScales)
}
