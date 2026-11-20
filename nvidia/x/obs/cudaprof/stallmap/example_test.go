package stallmap_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
)

func Example() {
	fn := &sass.Function{Name: "scale", Instructions: []sass.Instruction{
		{Address: 0x00, Opcode: "LDG.E", SourceFile: "scale.cu", SourceLine: 7},
		{Address: 0x10, Opcode: "FMUL", SourceFile: "scale.cu", SourceLine: 7},
		{Address: 0x20, Opcode: "STG.E", SourceFile: "scale.cu", SourceLine: 8},
	}}
	samples := []limiter.PCSample{
		{Function: "scale", Offset: 0x10, Stalls: map[string]uint64{"smsp__pcsamp_warps_issue_stalled_long_scoreboard": 90}},
		{Function: "scale", Offset: 0x20, Stalls: map[string]uint64{"smsp__pcsamp_warps_issue_stalled_lg_throttle": 10}},
	}
	m, err := stallmap.Build("scale", samples, fn, nil)
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, l := range m.Hot(2) {
		fmt.Printf("%s:%d %d %s\n", l.File, l.Line, l.Samples, l.Top)
	}
	// Output:
	// scale.cu:7 90 long_scoreboard
	// scale.cu:8 10 lg_throttle
}
