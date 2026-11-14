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

// The trailing attributes in cuda-tile v13.5.0 Ops.td:2133,2350 have
// commas in their descriptions. Those commas are not template separators.
func TestParseTrailingArgumentVersion(t *testing.T) {
	const src = `
def CudaTile_ForOp : CudaTileControlFlowOpDef<"for", "13.1", []> {
 let arguments = (ins
  CudaTileArg<AnyType, "The step.", "13.1">:$step,
  CudaTileArg<UnitAttr, "If present, use unsigned integer comparison for loop termination.", "13.2">:$unsignedCmp
 );
}
def CudaTile_FToIOp : CudaTileArithOpDef<"ftoi", "13.1", []> {
 let arguments = (ins
  CudaTileArg<AnyType, "The input.", "13.1">:$from,
  CudaTileArg<UnitAttr, "If present, use saturating conversion (clamp out-of-range values).", "13.4">:$saturating);
}
`
	ops, err := parseOps([]byte(src), map[string]uint32{"CudaTile_ForOp": 0x29, "CudaTile_FToIOp": 0x2b})
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		index         int
		name, version string
	}{{0, "unsignedCmp", "13.2"}, {1, "saturating", "13.4"}} {
		t.Run(tc.name, func(t *testing.T) {
			args := ops[tc.index].Args
			if len(args) != 2 {
				t.Fatalf("arguments=%+v, want two", args)
			}
			got := args[len(args)-1]
			if got.Name != tc.name || got.Version != tc.version || got.Kind != ArgUnitAttribute {
				t.Fatalf("last argument=%+v, want %s UnitAttr since %s", got, tc.name, tc.version)
			}
		})
	}
}

// The predicate of assume is an attribute interface in cuda-tile v13.5.0
// Ops.td:374, and the writer serializes it before the operand.
func TestParseAttributeInterface(t *testing.T) {
	const src = `
def CudaTile_AssumeOp : CudaTileMiscOpDef<"assume", "13.1", []> {
  let arguments = (ins CudaTileArg<AnyType, "The value to attach the predicate to.", "13.1">:$value,
                       CudaTileArg<CudaTile_AssumePredicateAttrInterface, "The predicate to attach to the value.", "13.1">:$predicate);
}
`
	ops, err := parseOps([]byte(src), map[string]uint32{"CudaTile_AssumeOp": 6})
	if err != nil {
		t.Fatal(err)
	}
	args := ops[0].Args
	if len(args) != 2 || args[0].Kind != ArgOperand || args[1].Name != "predicate" || args[1].Kind != ArgAttribute {
		t.Fatalf("arguments = %+v, want an operand and the attribute predicate", args)
	}
}
