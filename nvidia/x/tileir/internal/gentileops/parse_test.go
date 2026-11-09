package main

import (
	"strings"
	"testing"
)

// TestParseOpsRegions checks region counting against definitions shaped
// as cuda-tile v13.5.0 Ops.td writes them: for's list on one line
// (Ops.td:2136) and if's across three lines (Ops.td:2694-2696).
func TestParseOpsRegions(t *testing.T) {
	const src = `
def CudaTile_ForOp : CudaTileControlFlowOpDef<"for", "13.1", [
    RecursiveMemoryEffects]> {
  let regions = (region SizedRegion<1>:$region);
}

def CudaTile_IfOp : CudaTileControlFlowOpDef<"if", "13.1", [
    NoRegionArguments, OpAsmOpInterface,
    RecursiveMemoryEffects]> {
  let regions = (region
    SizedRegion<1>:$thenRegion, MaxSizedRegion<1>:$elseRegion
  );
}

def CudaTile_AddFOp : CudaTileArithOpDef<"addf", "13.1", [Pure]> {
}
`
	ops, err := parseOps([]byte(src), map[string]uint32{"CudaTile_ForOp": 0x29, "CudaTile_IfOp": 0x32, "CudaTile_AddFOp": 0x2})
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]int{"CudaTile_ForOp": 1, "CudaTile_IfOp": 2, "CudaTile_AddFOp": 0}
	for _, op := range ops {
		if op.Regions != want[op.Def] {
			t.Errorf("%s: %d regions, want %d", op.Def, op.Regions, want[op.Def])
		}
		delete(want, op.Def)
	}
	if len(want) != 0 {
		t.Errorf("not parsed: %v", want)
	}
}

// TestParseOpsUnreadableRegions checks that a region list the parser
// cannot read stops generation instead of becoming zero regions.
func TestParseOpsUnreadableRegions(t *testing.T) {
	const src = `
def CudaTile_OddOp : CudaTileCoreOpDef<"odd", "13.1", []> {
  let regions = (regions_of SizedRegion<1>:$r);
}
`
	_, err := parseOps([]byte(src), map[string]uint32{"CudaTile_OddOp": 0x7f})
	if err == nil || !strings.Contains(err.Error(), "CudaTile_OddOp") {
		t.Fatalf("parseOps = %v, want an error naming CudaTile_OddOp", err)
	}
}
