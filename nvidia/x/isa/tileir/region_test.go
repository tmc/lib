package tileir_test

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// forReduceText is a for loop whose body sums %x with a nested reduce.
const forReduceText = `cuda_tile.module @m {
  cuda_tile.func @k(%x: tile<8xf32>) -> (tile<f32>) {
    %lb = cuda_tile.constant {value = 0} : tile<i32>
    %ub = cuda_tile.constant {value = 4} : tile<i32>
    %st = cuda_tile.constant {value = 1} : tile<i32>
    %z = cuda_tile.constant {value = 0.0} : tile<f32>
    %r = cuda_tile.for %lb, %ub, %st, %z : tile<f32> {
    ^bb0(%iv: tile<i32>, %acc: tile<f32>):
      %s = cuda_tile.reduce %x, {dim = 0, identities = [0e+00 : f32]} : tile<f32> {
      ^bb0(%a: tile<f32>, %b: tile<f32>):
        %t = cuda_tile.addf %a, %b, {rounding_mode = nearest_even} : tile<f32>
        cuda_tile.yield %t
      }
      %n = cuda_tile.addf %acc, %s, {rounding_mode = nearest_even} : tile<f32>
      cuda_tile.continue %n
    }
    cuda_tile.return %r
  }
}
`

func TestRegionParsePrint(t *testing.T) {
	m, err := tileir.ParseString(forReduceText)
	if err != nil {
		t.Fatal(err)
	}
	fn := m.Functions[0]
	if len(fn.Operations) != 6 {
		t.Fatalf("function has %d top-level operations, want 6", len(fn.Operations))
	}
	loop := fn.Operations[4]
	if loop.OpCode != "cuda_tile.for" || len(loop.Regions) != 1 || len(loop.Regions[0].Blocks) != 1 {
		t.Fatalf("for = %+v", loop)
	}
	body := loop.Regions[0].Blocks[0]
	if len(body.Args) != 2 || body.Args[0].Name != "%iv" || body.Args[1].TypeVal == nil || len(body.Operations) != 3 {
		t.Fatalf("for block = %+v", body)
	}
	red := body.Operations[0]
	if red.OpCode != "cuda_tile.reduce" || len(red.Regions) != 1 || len(red.Regions[0].Blocks[0].Operations) != 2 ||
		red.Attributes != "{dim = 0, identities = [0e+00 : f32]}" || red.Type != "tile<f32>" {
		t.Fatalf("reduce = %+v", red)
	}
	if got := m.String(); got != forReduceText {
		t.Fatalf("printed text differs:\n%s\nwant:\n%s", got, forReduceText)
	}
	again, err := tileir.ParseString(m.String())
	if err != nil {
		t.Fatal(err)
	}
	if !sameOps(fn.Operations, again.Functions[0].Operations) {
		t.Fatal("Parse(print(m)) differs from m")
	}
	if err := m.CheckOpTable(); err != nil {
		t.Fatal(err)
	}
}

// sameOps reports whether a and b have the same fields, regions included.
func sameOps(a, b []*tileir.Operation) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		x, y := a[i], b[i]
		if !slices.Equal(x.Results, y.Results) || x.OpCode != y.OpCode || !slices.Equal(x.Operands, y.Operands) ||
			x.Attributes != y.Attributes || x.Type != y.Type || x.LocRef != y.LocRef || len(x.Regions) != len(y.Regions) {
			return false
		}
		for j := range x.Regions {
			if len(x.Regions[j].Blocks) != len(y.Regions[j].Blocks) {
				return false
			}
			for k, xb := range x.Regions[j].Blocks {
				yb := y.Regions[j].Blocks[k]
				if len(xb.Args) != len(yb.Args) || !sameOps(xb.Operations, yb.Operations) {
					return false
				}
				for l := range xb.Args {
					if xb.Args[l].Name != yb.Args[l].Name || xb.Args[l].Type != yb.Args[l].Type {
						return false
					}
				}
			}
		}
	}
	return true
}

// regionOps returns the for operation of m and its block, and the nested
// reduce and its block.
func regionOps(m *tileir.Module) (loop *tileir.Operation, body *tileir.RegionBlock, red *tileir.Operation, redBody *tileir.RegionBlock) {
	loop = m.Functions[0].Operations[4]
	body = loop.Regions[0].Blocks[0]
	red = body.Operations[0]
	return loop, body, red, red.Regions[0].Blocks[0]
}

func TestRegionCheckOpTable(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(m *tileir.Module)
		want   string
	}{
		{"dropped yield", func(m *tileir.Module) {
			_, _, _, rb := regionOps(m)
			rb.Operations = rb.Operations[:1]
		}, "cuda_tile.reduce region 0 does not end in a terminator"},
		{"yield before end", func(m *tileir.Module) {
			_, _, _, rb := regionOps(m)
			rb.Operations = []*tileir.Operation{rb.Operations[1], rb.Operations[0]}
		}, "has cuda_tile.yield before its end"},
		{"reduce block args", func(m *tileir.Module) {
			_, _, _, rb := regionOps(m)
			rb.Args = rb.Args[:1]
		}, "cuda_tile.reduce block has 1 arguments, want 2"},
		{"for block args", func(m *tileir.Module) {
			_, body, _, _ := regionOps(m)
			body.Args = body.Args[1:]
		}, "cuda_tile.for block has 1 arguments, want 2"},
		{"empty region", func(m *tileir.Module) {
			loop, _, _, _ := regionOps(m)
			loop.Regions[0].Blocks = nil
		}, "cuda_tile.for region 0 has 0 blocks, want 1"},
		{"empty block", func(m *tileir.Module) {
			loop, body, _, _ := regionOps(m)
			loop.Regions[0].Blocks[0] = &tileir.RegionBlock{Args: body.Args}
		}, "cuda_tile.for region 0 has an empty block"},
		{"two regions", func(m *tileir.Module) {
			_, _, red, _ := regionOps(m)
			red.Regions = append(red.Regions, red.Regions[0])
		}, "cuda_tile.reduce has 2 regions, want 1"},
		{"continue operands", func(m *tileir.Module) {
			_, body, _, _ := regionOps(m)
			body.Operations[2].Operands = nil
		}, "cuda_tile.continue in cuda_tile.for has 0 operands, want 1"},
		{"yield ends for", func(m *tileir.Module) {
			_, body, _, _ := regionOps(m)
			body.Operations[2].OpCode = "cuda_tile.yield"
		}, "cuda_tile.for region ends in cuda_tile.yield, want cuda_tile.continue"},
		{"for results", func(m *tileir.Module) {
			loop, _, _, _ := regionOps(m)
			loop.Results = nil
		}, "cuda_tile.for has 0 results, want 1"},
		{"nested op", func(m *tileir.Module) {
			_, _, _, rb := regionOps(m)
			rb.Operations[0].Attributes = ""
		}, `missing required attribute "rounding_mode"`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m, err := tileir.ParseString(forReduceText)
			if err != nil {
				t.Fatal(err)
			}
			tt.mutate(m)
			err = m.CheckOpTable()
			if !errors.Is(err, tileir.ErrOpTable) || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("CheckOpTable = %v, want %q", err, tt.want)
			}
		})
	}
}
