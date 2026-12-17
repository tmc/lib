package tileir_test

import (
	"bytes"
	"reflect"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func TestSemanticLineInfo(t *testing.T) {
	for _, tc := range []struct {
		name string
		n    int
	}{
		{"singleton", 1},
		{"vector", 5},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := graph.NewGraph()
			x := g.AddInput("x", []int{tc.n}, graph.Float32)
			y := g.AddInput("y", []int{tc.n}, graph.Float32)
			x.SourceLoc = graph.SourceLocation{File: "input.go", Line: 11, Function: "input", Callers: []graph.Frame{{File: "caller.go", Line: 12}}}
			sum := g.AddBinary("add", y, x)
			sum.SourceLoc = graph.SourceLocation{File: "add.go", Line: 33, Function: "build"}
			testSemanticGraph(t, g, tileir.Location{File: "add.go", Line: 33, Column: 1, Scope: "build"}, map[string][]int{
				"load_ptr_tko": {11, 0}, "addf": {33}, "store_ptr_tko": {33}, "return": {0},
			})
		})
	}
	t.Run("matmul", func(t *testing.T) {
		g, _ := matmulGraph(t, 1, 1, 2, true)
		testSemanticGraph(t, g, tileir.Location{File: "product.go", Line: 30, Column: 1}, map[string][]int{
			"load_ptr_tko": {10, 20, 10, 20}, "mulf": {30, 30}, "addf": {30, 30}, "store_ptr_tko": {30},
		})
	})
	t.Run("two reductions", func(t *testing.T) {
		g := graph.NewGraph()
		x := g.AddInput("x", []int{2}, graph.Float32)
		x.SourceLoc = graph.SourceLocation{File: "input.go", Line: 11}
		sum := g.AddReduce("sum", x, 0)
		sum.SourceLoc = graph.SourceLocation{File: "reduce.go", Line: 33, Function: "sum"}
		maximum := g.AddReduce("max", x, 0)
		maximum.SourceLoc = graph.SourceLocation{File: "max.go", Line: 44, Function: "maximum"}
		testSemanticGraph(t, g, tileir.Location{File: "reduce.go", Line: 33, Column: 1, Scope: "sum"}, map[string][]int{
			"load_ptr_tko": {11, 11, 11, 11}, "addf": {33, 33}, "cmpf": {44, 44}, "store_ptr_tko": {33, 44},
		})
	})
}

func testSemanticGraph(t *testing.T, g *graph.Graph, scope tileir.Location, lines map[string][]int) {
	t.Helper()
	snap, err := g.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	lower := func(lineInfo bool) *tileir.LoweringResult {
		t.Helper()
		r, err := tileir.LowerSemanticRegion(snap, tileir.LowerOptions{LineInfo: lineInfo})
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	checkSemanticLines(t, lower(false), lower(true), scope, lines)
}

func TestSemanticLineInfoAttention(t *testing.T) {
	snap := attentionGraphEdit(t, 2, 1, graph.Float32, func(nodes []*graph.Node) {
		for i, node := range nodes {
			node.SourceLoc = graph.SourceLocation{File: "attention.go", Line: i + 1, Function: "attention"}
		}
	})
	c, err := egraph.NewCheckedOnlineAttentionCandidate(snap,
		map[string][]float32{"scores": {0, 0}, "values": {3, -1}}, 1, egraph.AttentionCandidatePolicy{})
	if err != nil {
		t.Fatal(err)
	}
	lower := func(lineInfo bool) *tileir.LoweringResult {
		t.Helper()
		a, err := tileir.LowerOnlineAttention(c, tileir.AttentionOptions{TileSize: 1, LineInfo: lineInfo})
		if err != nil {
			t.Fatal(err)
		}
		if err := a.Verify(); err != nil {
			t.Fatal(err)
		}
		return a.Result()
	}
	checkSemanticLines(t, lower(false), lower(true), tileir.Location{File: "attention.go", Line: 9, Column: 1, Scope: "attention"}, map[string][]int{
		"load_ptr_tko": {1, 2, 1, 2}, "cmpf": {3}, "subf": {4, 4, 4}, "exp": {5, 5, 5},
		"addf": {6, 9, 6, 9, 6, 9, 6, 9}, "divf": {7}, "store_ptr_tko": {9},
	})
}

func checkSemanticLines(t *testing.T, plain, located *tileir.LoweringResult, scope tileir.Location, lines map[string][]int) {
	t.Helper()
	if plain.Grid != located.Grid || !reflect.DeepEqual(plain.Schema, located.Schema) || plain.Source != located.Source {
		t.Fatal("line information changed the launch contract or C++ source")
	}
	if err := located.Memory.Verify(located); err != nil {
		t.Fatal(err)
	}
	for _, version := range tileir.ASTBytecodeVersions() {
		t.Run(version.String(), func(t *testing.T) {
			decode := func(r *tileir.LoweringResult, debug bool) *tileir.BytecodeFunction {
				t.Helper()
				code, err := r.Module.EncodeBytecodeVersion(version)
				if err != nil {
					t.Fatal(err)
				}
				if section(t, code, tileir.SectionDebug) != debug {
					t.Fatalf("debug section presence, want %v", debug)
				}
				bm, err := tileir.DecodeBytecodeBytes(code)
				if err != nil {
					t.Fatal(err)
				}
				if bm.ASTDecodeError != nil || bm.Functions[0].BodyDecodeError != nil {
					t.Fatalf("decode: %v, %v", bm.ASTDecodeError, bm.Functions[0].BodyDecodeError)
				}
				return bm.Functions[0]
			}
			fn := decode(located, true)
			if !bytes.Equal(fn.BodyBytes, decode(plain, false).BodyBytes) {
				t.Error("line information changed the function body")
			}
			if fn.Loc != scope {
				t.Errorf("scope = %#v, want %#v", fn.Loc, scope)
			}
			for code, want := range lines {
				var got []int
				for _, op := range fn.Operations {
					if op.OpCode == "cuda_tile."+code {
						got = append(got, op.Loc.Line)
					}
				}
				if !slices.Equal(got, want) {
					t.Errorf("%s lines = %v, want %v", code, got, want)
				}
			}
			for _, ref := range located.Memory.References() {
				var want []tileir.Location
				if ref.Location.File != "" {
					name := scope.Scope
					if name == "" {
						name = fn.Name
					}
					want = []tileir.Location{{File: ref.Location.File, Line: ref.Location.Line, Column: 1, Scope: name}}
				}
				for _, i := range ref.Operations {
					op := fn.Operations[i]
					if loc := located.Module.Functions[0].Operations[i].Loc; op.Loc != loc {
						t.Errorf("operation %d location = %#v, want %#v", i, op.Loc, loc)
					}
					if got := fn.SourceLocations(op); !slices.Equal(got, want) {
						t.Errorf("operation %d frames = %#v, want %#v", i, got, want)
					}
				}
			}
		})
	}
	located.Module.Functions[0].Loc.Line++
	if located.Memory.Verify(located) == nil {
		t.Error("changed location retained the binding")
	}
}
