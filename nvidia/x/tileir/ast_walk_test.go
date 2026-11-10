package tileir

import (
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/tileiras"
)

// nestedModule has a reduce inside a for inside the entry, each op with a
// source location on its own line of k.cu.
const nestedModule = `cuda_tile.module @m {
  cuda_tile.entry @k(%x: !cuda_tile.tile<f32>) {
    %lb = cuda_tile.constant {value = 0} : !cuda_tile.tile<i32> loc(#loc1)
    %r = cuda_tile.for %lb, %lb, %lb, %x : !cuda_tile.tile<f32> {
    ^bb0(%iv: !cuda_tile.tile<i32>, %acc: !cuda_tile.tile<f32>):
      %v = cuda_tile.constant {value = [1.0, 2.0]} : !cuda_tile.tile<2xf32> loc(#loc3)
      %s = cuda_tile.reduce %v, {dim = 0, identities = [0e+00 : f32]} : !cuda_tile.tile<f32> {
      ^bb0(%a: !cuda_tile.tile<f32>, %b: !cuda_tile.tile<f32>):
        %ab = cuda_tile.addf %a, %b, {rounding_mode = nearest_even} : !cuda_tile.tile<f32> loc(#loc5)
        cuda_tile.yield %ab
      }
      cuda_tile.continue %s
    }
    cuda_tile.return
  }
}
#loc1 = loc("k.cu":1:1)
#loc3 = loc("k.cu":3:1)
#loc5 = loc("k.cu":5:1)
`

// TestAllOperationsReachesRegions checks that the lookups over a function
// see operations in regions: AllOperations in program order, FilterOps,
// OperationAtLine, Summary, location resolution and remark attachment.
func TestAllOperationsReachesRegions(t *testing.T) {
	mod, err := ParseString(nestedModule)
	if err != nil {
		t.Fatal(err)
	}
	fn := mod.FindFunction("k")
	var got []string
	for _, op := range fn.AllOperations() {
		got = append(got, op.OpCode)
	}
	want := []string{
		"cuda_tile.constant", "cuda_tile.for", "cuda_tile.constant", "cuda_tile.reduce",
		"cuda_tile.addf", "cuda_tile.yield", "cuda_tile.continue", "cuda_tile.return",
	}
	if !slices.Equal(got, want) {
		t.Fatalf("AllOperations = %q, want %q", got, want)
	}
	if n := len(mod.AllOperations()); n != len(want) {
		t.Errorf("Module.AllOperations has %d operations, want %d", n, len(want))
	}
	if s := fn.Summary(); s.Total != len(want) || s.Counts["cuda_tile.addf"] != 1 {
		t.Errorf("Summary = %d total, %d addf; want %d, 1", s.Total, s.Counts["cuda_tile.addf"], len(want))
	}
	if s := mod.Summary(); s.Counts["cuda_tile.addf"] != 1 {
		t.Errorf("Module.Summary counts %d addf, want 1", s.Counts["cuda_tile.addf"])
	}

	addfs := fn.FilterOps(func(op *Operation) bool { return op.OpCode == "cuda_tile.addf" })
	if len(addfs) != 1 {
		t.Fatalf("FilterOps found %d addf, want 1", len(addfs))
	}
	addf := addfs[0]
	if op := fn.OperationAtLine(addf.Line); op != addf {
		t.Errorf("OperationAtLine(%d) = %v, want the addf", addf.Line, op)
	}
	if addf.Loc.File != "k.cu" || addf.Loc.Line != 5 {
		t.Errorf("addf location = %v, want k.cu:5", addf.Loc)
	}

	mod.AttachRemarks([]tileiras.Remark{{Kind: "Passed", File: "k.cu", Line: 5, Function: "k"}})
	if len(addf.Remarks) != 1 {
		t.Errorf("addf has %d remarks, want the one at k.cu:5", len(addf.Remarks))
	}
}
