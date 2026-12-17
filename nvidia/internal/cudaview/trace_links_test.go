package cudaview

import (
	"slices"
	"testing"
)

func TestTraceLinksWithoutRawMLIR(t *testing.T) {
	tiers := []PipelineTier{
		{Language: "mlir", FileName: "a.tile", Lines: []PipelineLine{{Num: 8}}},
		{Language: "ptx", Lines: []PipelineLine{{Num: 19, Kernel: "K", Opcode: "add", Locations: []SourceLocation{{File: "a.tile", Line: 8}}}}},
		{Language: "sass", Lines: []PipelineLine{{Num: 1, Kernel: "K", PTXLine: 19}, {Num: 2, Kernel: "J", PTXLine: 19}}},
	}
	BindTraceLinks(tiers)
	ptx := tiers[1].Lines[0].TraceKeys
	if !slices.Contains(ptx, "src:a.tile:8") || !slices.Contains(ptx, ptxTraceKey("K", 19)) || !slices.Equal(tiers[0].Lines[0].TraceKeys, []string{"src:a.tile:8"}) || !slices.Equal(tiers[2].Lines[0].TraceKeys, []string{ptxTraceKey("K", 19)}) || slices.Contains(tiers[2].Lines[1].TraceKeys, ptxTraceKey("K", 19)) {
		t.Fatalf("unexpected links: %+v", tiers)
	}
}
