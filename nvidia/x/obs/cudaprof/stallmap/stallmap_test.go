package stallmap

import (
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
)

func testFunction() *sass.Function {
	return &sass.Function{Name: "k", Instructions: []sass.Instruction{
		{Address: 0x00, Opcode: "S2R", Operands: "R0, SR_TID.X", SourceFile: "/src/dir/k.cu", SourceLine: 3},
		{Address: 0x10, Opcode: "LDG.E", Operands: "R2, desc[UR4][R2.64]", SourceFile: "/src/dir/k.cu", SourceLine: 4},
		{Address: 0x20, Opcode: "FADD", Operands: "R2, R2, 1", SourceFile: "/src/dir/k.cu", SourceLine: 4},
		{Address: 0x30, Opcode: "BAR.SYNC", Operands: "0x0", SourceFile: "/src/dir/k.cu", SourceLine: 5},
		{Address: 0x40, Opcode: "EXIT"},
	}}
}

func TestBuild(t *testing.T) {
	samples := []limiter.PCSample{
		{Function: "k", Offset: 0x10, Stalls: map[string]uint64{"smsp__pcsamp_warps_issue_stalled_long_scoreboard": 7, "smsp__pcsamp_warps_issue_stalled_selected": 1}},
		{Function: "k", Offset: 0x20, Stalls: map[string]uint64{"smsp__pcsamp_warps_issue_stalled_long_scoreboard": 3, "smsp__pcsamp_warps_issue_stalled_long_scoreboard_not_issued": 3}},
		{Function: "k", Offset: 0x30, Stalls: map[string]uint64{"barrier": 4}},
		{Function: "k", Offset: 0x40, Stalls: map[string]uint64{"selected": 2}},
		{Function: "k", Offset: 0x99, Stalls: map[string]uint64{"selected": 5}},
		{Function: "other", Offset: 0x10, Stalls: map[string]uint64{"barrier": 100}},
	}
	m, err := Build("k", samples, testFunction(), []byte("cubin"))
	if err != nil {
		t.Fatal(err)
	}
	if m.Schema != Schema || m.CubinSHA256 == "" {
		t.Errorf("schema %q sha %q", m.Schema, m.CubinSHA256)
	}
	if m.TotalSamples != 22 || m.UnknownSamples != 5 || m.UnlocatedSamples != 2 {
		t.Errorf("total %d unknown %d unlocated %d, want 22 5 2", m.TotalSamples, m.UnknownSamples, m.UnlocatedSamples)
	}
	if len(m.PCs) != 5 {
		t.Fatalf("pcs = %d, want every instruction (5)", len(m.PCs))
	}
	if pc := m.PCs[1]; pc.Samples != 8 || pc.Top != "long_scoreboard" || pc.File != "k.cu" {
		t.Errorf("pc 0x10 = %+v", pc)
	}
	hot := m.Hot(2)
	if len(hot) != 2 || hot[0].Line != 4 || hot[0].Samples != 11 || hot[0].Top != "long_scoreboard" || !slices.Equal(hot[0].PCs, []uint64{0x10, 0x20}) {
		t.Errorf("hot = %+v", hot)
	}
	if hot[1].Line != 5 || hot[1].Top != "barrier" {
		t.Errorf("second hot line = %+v", hot[1])
	}
	want := []Reason{{"long_scoreboard", 10}, {"barrier", 4}, {"selected", 3}}
	if !slices.Equal(m.Reasons, want) {
		t.Errorf("reasons = %v, want %v", m.Reasons, want)
	}
}

func TestBuildErrors(t *testing.T) {
	if _, err := Build("", nil, testFunction(), nil); err == nil {
		t.Error("empty kernel: want error")
	}
	if _, err := Build("k", nil, &sass.Function{}, nil); err == nil {
		t.Error("no instructions: want error")
	}
}
