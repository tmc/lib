package afmoe

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

func TestGroupedMoEExpertTileCounts(t *testing.T) {
	src := AfmoeTensorCoreCUDA()
	asm := compileHazardPTX(t, src, "sm_80", "-lineinfo")
	mod, err := ptx.ParseString(asm)
	if err != nil {
		t.Fatal(err)
	}
	overflow := make(map[int]bool)
	for _, f := range checkPTXHazards(t, asm) {
		if f.Rule == "index-overflow" {
			overflow[f.Line] = true
		}
	}
	lines := strings.Split(src, "\n")
	for _, name := range []string{
		"afmoe_grouped_moe_gate_up_mma_bf16",
		"afmoe_grouped_moe_down_mma_bf16",
		"afmoe_grouped_moe_gate_up_mxfp8",
	} {
		t.Run(name, func(t *testing.T) {
			k := mod.Kernel(name)
			if k == nil {
				t.Fatalf("missing PTX entry %s", name)
			}
			// Other products feed memory addresses in the same kernel.
			// Use nvcc's source locations to isolate the expert tile count.
			found := false
			for _, inst := range k.Instructions {
				n := inst.Loc.Line
				if !strings.HasSuffix(inst.Loc.File, ".cu") || n < 1 || n > len(lines) {
					continue
				}
				if !strings.Contains(lines[n-1], " expert_tiles = ") {
					continue
				}
				if inst.Mnemonic != "mul" && inst.Mnemonic != "mad" {
					continue
				}
				found = true
				if overflow[inst.Line] {
					t.Errorf("PTX line %d: index-overflow in expert tile count: %s", inst.Line, inst.Raw)
				}
			}
			if !found {
				t.Error("could not locate the expert tile product in PTX")
			}
		})
	}
}
