package capturefiles

import (
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/cudasass"
)

func TestLocationPCSASSOrdinal(t *testing.T) {
	disasm := &cudasass.Disassembly{Functions: []*cudasass.Function{{
		Name: "k06",
		Instructions: []cudasass.Instruction{
			{Address: 0x00, Opcode: "MOV"},
			{Address: 0x10, Opcode: "LDG.E"},
			{Address: 0x20, Opcode: "FADD"},
		},
	}}}
	frame := func(addr uint64, line int64) *profile.Location {
		return &profile.Location{
			Address: addr,
			Line: []profile.Line{
				{Function: &profile.Function{Name: "k06.SASS", Filename: "module-0000.sass"}, Line: line},
				{Function: &profile.Function{Name: "k06", Filename: "k06.cu"}, Line: 19},
			},
		}
	}
	tests := []struct {
		name   string
		loc    *profile.Location
		disasm *cudasass.Disassembly
		want   uint64
	}{
		{"ordinal 3 is the third instruction", frame(0, 3), disasm, 0x20},
		{"ordinal 1 is the first instruction", frame(0, 1), disasm, 0x00},
		{"ordinal past the function is not resolved", frame(0, 4), disasm, 0},
		{"no disassembly cannot resolve an ordinal", frame(0, 3), nil, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			kName, pc := LocationPC(tt.loc, &profile.Sample{}, nil, tt.disasm)
			if kName != "k06" || pc != tt.want {
				t.Errorf("LocationPC = %q, 0x%x; want %q, 0x%x", kName, pc, "k06", tt.want)
			}
		})
	}
}
