package main

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"go/ast"
	"go/parser"
	"go/printer"
	"go/token"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// embedHiddens are the hidden sizes TestQwenEmbeddingHost looks up a row
// of: Qwen2.5-0.5B's, which 256 does not divide, and DefaultQwenConfig's.
var embedHiddens = []int{896, 1024}

const (
	embedVocab = 5 // rows in the test embedding table
	embedToken = 3 // the row looked up
)

// embedRow is row tok of the test table for hidden: distinct, finite and
// different from its neighbours' rows.
func embedRow(hidden, tok int) []float32 {
	row := make([]float32, hidden)
	for i := range row {
		row[i] = float32(tok*100000+i) + 0.25
	}
	return row
}

// embedBad runs QwenEmbeddingLookup from src for each hidden size, on a
// grid of grid(hidden) blocks of 256 threads, into an output poisoned with
// NaN, and returns by size the number of outputs that are not row
// embedToken of the table.
func embedBad(t *testing.T, src string, grid func(hidden int) uint32) []int {
	t.Helper()
	var bufs []cudahostemu.Buffer
	var launch []string
	for c, hidden := range embedHiddens {
		var table []float32
		for tok := range embedVocab {
			table = append(table, embedRow(hidden, tok)...)
		}
		tokIn := binary.LittleEndian.AppendUint32(nil, embedToken)
		bufs = append(bufs,
			cudahostemu.Buffer{Name: fmt.Sprint("e", c), CType: "float", Data: f32Bytes(table)},
			cudahostemu.Buffer{Name: fmt.Sprint("tok", c), CType: "int", Data: tokIn},
			cudahostemu.Buffer{Name: fmt.Sprint("o", c), CType: "float", Data: cudahostemu.Poison(4 * hidden)},
		)
		launch = append(launch, fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(256), 0, QwenEmbeddingLookup, e%d, tok%d, o%d, %d)",
			grid(hidden), c, c, c, hidden))
	}
	out := emuRun(t, src, strings.Join(launch, ";\n    "), bufs)
	bad := make([]int, len(embedHiddens))
	for c, hidden := range embedHiddens {
		got := out[fmt.Sprint("o", c)]
		for i, w := range embedRow(hidden, embedToken) {
			if g := math.Float32frombits(binary.LittleEndian.Uint32(got[4*i:])); g != w {
				bad[c]++
			}
		}
	}
	return bad
}

// forwardGrid is the embedding grid ForwardToken launches with.
func forwardGrid(hidden int) uint32 { return ceilDiv(hidden, 256) }

// TestQwenEmbeddingHost checks that QwenEmbeddingLookup, launched as
// ForwardToken launches it, writes every hidden element, each equal to
// the token's embedding row.
func TestQwenEmbeddingHost(t *testing.T) {
	for name, src := range qwenSources(t) {
		for c, n := range embedBad(t, src, forwardGrid) {
			if n != 0 {
				t.Errorf("%s: hidden %d: %d of %d outputs are not the embedding row", name, embedHiddens[c], n, embedHiddens[c])
			}
		}
	}
}

// TestQwenEmbeddingHostMutants checks that TestQwenEmbeddingHost sees
// the one-block launch ForwardToken had, which writes only the first 256
// elements: every size must fail.
func TestQwenEmbeddingHostMutants(t *testing.T) {
	for c, n := range embedBad(t, qwenSources(t)["fused"], func(int) uint32 { return 1 }) {
		if want := embedHiddens[c] - 256; n != want {
			t.Errorf("one-block mutant: hidden %d: %d outputs wrong, want %d", embedHiddens[c], n, want)
		}
	}
}

func TestCeilDiv(t *testing.T) {
	tests := []struct {
		n, d int
		want uint32
	}{
		{1, 256, 1},
		{256, 256, 1},
		{257, 256, 2},
		{896, 256, 4},
		{1024, 256, 4},
		{3584, 256, 14},
		{5120, 256, 20},
	}
	for _, tt := range tests {
		if got := ceilDiv(tt.n, tt.d); got != tt.want {
			t.Errorf("ceilDiv(%d, %d) = %d, want %d", tt.n, tt.d, got, tt.want)
		}
		if got := uint64(ceilDiv(tt.n, tt.d)) * uint64(tt.d); got < uint64(tt.n) {
			t.Errorf("ceilDiv(%d, %d) blocks of %d cover %d < %d", tt.n, tt.d, tt.d, got, tt.n)
		}
	}
}

// embedLaunch returns the Grid and Block x arguments of the
// cudalaunch.Kernel(rt.engine.embedFn).Grid(...).Block(...) chain in the
// Go source src.
func embedLaunch(src []byte) (grid, block string, err error) {
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "gpu_engine.go", src, 0)
	if err != nil {
		return "", "", err
	}
	text := func(e ast.Expr) string {
		var b bytes.Buffer
		printer.Fprint(&b, fset, e)
		return b.String()
	}
	n := 0
	ast.Inspect(f, func(node ast.Node) bool {
		call, ok := node.(*ast.CallExpr)
		if !ok {
			return true
		}
		sel, ok := call.Fun.(*ast.SelectorExpr)
		if !ok || sel.Sel.Name != "Block" || len(call.Args) != 3 {
			return true
		}
		g, ok := sel.X.(*ast.CallExpr)
		if !ok {
			return true
		}
		gsel, ok := g.Fun.(*ast.SelectorExpr)
		if !ok || gsel.Sel.Name != "Grid" || len(g.Args) != 3 {
			return true
		}
		k, ok := gsel.X.(*ast.CallExpr)
		if !ok || text(k) != "cudalaunch.Kernel(rt.engine.embedFn)" {
			return true
		}
		n++
		grid, block = text(g.Args[0]), text(call.Args[0])
		return true
	})
	if n != 1 {
		return "", "", fmt.Errorf("found %d embedding launches, want 1", n)
	}
	return grid, block, nil
}

// TestForwardTokenEmbeddingLaunch checks that ForwardToken launches
// QwenEmbeddingLookup with the geometry TestQwenEmbeddingHost runs:
// ceilDiv(cfg.HiddenSize, 256) blocks of 256 threads. The one-block
// launch it had must fail the check.
func TestForwardTokenEmbeddingLaunch(t *testing.T) {
	const wantGrid, wantBlock = "ceilDiv(cfg.HiddenSize, 256)", "256"
	src, err := os.ReadFile("gpu_engine.go")
	if err != nil {
		t.Fatal(err)
	}
	grid, block, err := embedLaunch(src)
	if err != nil {
		t.Fatal(err)
	}
	if grid != wantGrid || block != wantBlock {
		t.Errorf("embedding launch Grid(%s).Block(%s), want Grid(%s).Block(%s)", grid, block, wantGrid, wantBlock)
	}

	old := "Grid(" + wantGrid + ", 1, 1)"
	if bytes.Count(src, []byte(old)) != 1 {
		t.Fatalf("gpu_engine.go does not contain %q once", old)
	}
	mutant := bytes.Replace(src, []byte(old), []byte("Grid(1, 1, 1)"), 1)
	if grid, _, err := embedLaunch(mutant); err != nil || grid == wantGrid {
		t.Errorf("one-block mutant: grid %q, err %v; want grid 1", grid, err)
	}
}
