package sass

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

func TestMathFingerprintPTX(t *testing.T) {
	k := &ptx.Kernel{Instructions: []ptx.Instruction{
		{Opcode: "shfl.sync.bfly.b32"}, {Opcode: "div.rn.f32"}, {Opcode: "div.approx.f32"},
		{Opcode: "rsqrt.approx.f32"}, {Opcode: "mul.rn.f32"}, {Opcode: "fma.rn.f32"},
	}}
	m := FingerprintMath(nil, k)
	if m.Source != "ptx" || m.SHFLModes["BFLY"] != 1 || m.SHFLModes["SYNC"] != 1 ||
		m.DivRNCount != 1 || m.RecipFMACount != 1 || m.RsqrtApprox != 1 || m.ContractionPct != 50 {
		t.Fatalf("fingerprint = %+v", m)
	}
}
