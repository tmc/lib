// SPDX-License-Identifier: Apache-2.0

package quant

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	nnhostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// TestAccProbeHostEmu runs the probe kernels under cudahostemu, whose MMA
// model (eg_emu_nvfp4_accumulate) is a C++ port of NVFP4MMAAccumulate.
// probe_mma must agree with NVFP4MMAAccumulate and probe_tree with
// treeModel bit for bit, on every recorded probe round and on random
// probes. That checks the port, the probes' operand encoding and the
// fragment layout without a GPU.
func TestAccProbeHostEmu(t *testing.T) {
	var probes []accProbe
	for _, r := range accRecordedRounds() {
		probes = append(probes, r.probes...)
	}
	probes = append(probes, accRandomProbes(rand.New(rand.NewPCG(5, 64)), 256)...)
	n := len(probes)
	in := newAccProbeInputs(t, probes)
	f32 := func(v []float32) []byte {
		b := make([]byte, 4*len(v))
		for i, f := range v {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(f))
		}
		return b
	}
	out, err := nnhostemu.Run(t.Context(), t.TempDir(), nnhostemu.Program{
		Source: accProbeSource,
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(32), 0, probe_mma, a, b, sa, sb, c, d);\n"+
			"eg_emu_launch(dim3(%d), dim3(32), 0, probe_tree, w, x, c, tree);", n, n),
		Buffers: []nnhostemu.Buffer{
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
	if errors.Is(err, nnhostemu.ErrNoCompiler) {
		t.Skip("no host C++ compiler; emulated kernel not run")
	}
	if err != nil {
		t.Fatal(err)
	}
	model := accDeclared(t)
	f := func(b []byte, i int) float32 { return math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:])) }
	for i, p := range probes {
		if got, want := f(out["d"], i*128), model(&p); math.Float32bits(got) != math.Float32bits(want) {
			t.Errorf("%s: emulated MMA = %v, NVFP4MMAAccumulate = %v", p.Name, got, want)
		}
		for e := 1; e < 128; e++ {
			if v := f(out["d"], i*128+e); v != p.C {
				t.Errorf("%s: output %d = %v, want c = %v", p.Name, e, v, p.C)
			}
		}
		if got, want := f(out["tree"], i), treeModel(p.C, p); math.Float32bits(got) != math.Float32bits(want) {
			t.Errorf("%s: tree = %v, want %v", p.Name, got, want)
		}
	}
}
