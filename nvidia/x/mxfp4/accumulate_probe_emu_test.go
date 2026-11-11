// SPDX-License-Identifier: Apache-2.0

package mxfp4

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// TestAccProbeHostEmu runs the probe kernels under cudahostemu, whose MMA
// model adds the products to c in k order in FP32, so probe_mma must give
// the seq-f32-rn predictions and probe_tree the treeModel ones, bit for
// bit. It checks the probes' operand encoding and fragment layout without
// a GPU; the device run then differs only in the instruction itself.
func TestAccProbeHostEmu(t *testing.T) {
	probes := accProbes()
	n := len(probes)
	in := newAccProbeInputs(t, probes)
	f32 := func(v []float32) []byte {
		b := make([]byte, 4*len(v))
		for i, f := range v {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(f))
		}
		return b
	}
	out, err := cudahostemu.Run(t.Context(), t.TempDir(), cudahostemu.Program{
		Source: accProbeSource,
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(32), 0, probe_mma, a, b, sa, sb, c, d);\n"+
			"eg_emu_launch(dim3(%d), dim3(32), 0, probe_tree, w, x, c, tree);", n, n),
		Buffers: []cudahostemu.Buffer{
			{Name: "a", CType: "uint8_t", Data: in.a},
			{Name: "b", CType: "uint8_t", Data: in.b},
			{Name: "sa", CType: "uint8_t", Data: in.sa},
			{Name: "sb", CType: "uint8_t", Data: in.sb},
			{Name: "c", CType: "float", Data: f32(in.c)},
			{Name: "w", CType: "float", Data: f32(in.w)},
			{Name: "x", CType: "float", Data: f32(in.x)},
			{Name: "d", CType: "float", Data: make([]byte, 4*n*128)},
			{Name: "tree", CType: "float", Data: make([]byte, 4*n)},
		},
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip("no host C++ compiler; emulated kernel not run")
	}
	if err != nil {
		t.Fatal(err)
	}
	preds := accPredictions()
	f := func(b []byte, i int) float32 { return math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:])) }
	measured := map[string]float32{}
	for i, p := range probes {
		measured[p.Name] = f(out["d"], i*128)
		for e := 1; e < 128; e++ {
			if v := f(out["d"], i*128+e); v != p.C {
				t.Errorf("%s: output %d = %v, want c = %v", p.Name, e, v, p.C)
			}
		}
		if got := f(out["tree"], i); math.Float32bits(got) != math.Float32bits(preds[i].Tree) {
			t.Errorf("%s: tree = %v, want %v", p.Name, got, preds[i].Tree)
		}
	}
	if got := accMatch(measured, preds); len(got) != 1 || got[0] != "seq-f32-rn" {
		t.Errorf("emulated MMA matches %v, want [seq-f32-rn]", got)
	}
}
