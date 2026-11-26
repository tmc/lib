package prefill_test

import (
	"fmt"
	"math"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/ir/lower"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/tile/prefill"
)

func ExampleBlockFP8_Module() {
	p := prefill.BlockFP8{Tokens: 65, Outputs: 160, Depth: 256}
	grid, err := p.Grid()
	if err != nil {
		fmt.Println(err)
		return
	}
	mod, err := p.Module()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(mod.Functions[0].Name, grid)
	// Output: block_fp8_prefill [2 10 1]
}

var shapes = []struct {
	name string
	prefill.BlockFP8
}{
	{"minimum", prefill.BlockFP8{Tokens: 64, Outputs: 16, Depth: 128}},
	{"tilesAndScaleBoundary", prefill.BlockFP8{Tokens: 65, Outputs: 145, Depth: 256}},
	{"packedFixture", prefill.BlockFP8{Tokens: 277, Outputs: 288, Depth: 512}},
}

func TestBlockFP8(t *testing.T) {
	for _, tc := range shapes {
		mod, err := tc.Module()
		if err != nil {
			t.Fatal(err)
		}
		t.Run(tc.name, func(t *testing.T) { checkBlockFP8(t, tc.BlockFP8, mod, false, tc.Grid) })
	}
}

func TestBlockFP8Dynamic(t *testing.T) {
	template := prefill.BlockFP8{Tokens: 512, Outputs: 145, Depth: 256}
	mod, err := template.DynamicModule()
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range []int{64, 65, 129} {
		p := template
		p.Tokens = m
		t.Run(fmt.Sprint(m), func(t *testing.T) { checkBlockFP8(t, p, mod, true, p.Grid) })
	}
}

func checkBlockFP8(t *testing.T, p prefill.BlockFP8, mod *tileir.Module, dynamic bool, launchGrid func() ([3]int, error)) {
	t.Helper()

	code, err := mod.EncodeBytecode()
	if err != nil {
		t.Fatal(err)
	}
	if !tileir.IsBytecode(code) {
		t.Fatal("invalid Tile IR bytecode")
	}

	m, n, k := p.Tokens, p.Outputs, p.Depth
	x, w := make([]uint8, m*k), make([]uint8, n*k)
	xs, ws := make([]float32, k/128*m), make([]float32, ((n+127)/128)*(k/128))
	for i := range x {
		x[i] = cuda.E4M3bits(float32((i/117+13*i)%57-28) / 8)
	}
	for i := range w {
		w[i] = cuda.E4M3bits(float32((i/91+7*i)%37-18) / 16)
	}
	for i := range xs {
		xs[i] = float32((i%19)+1) / 57
	}
	for i := range ws {
		ws[i] = float32((7*i%17)+1) / 11
	}
	// Guard both sides of the logical output against tail stores.
	storage := make([]float32, m*n+2)
	storage[0], storage[len(storage)-1] = 123, -456
	y := storage[1 : len(storage)-1]
	for i := range y {
		y[i] = float32(math.NaN())
	}
	grid, err := launchGrid()
	if err != nil {
		t.Fatal(err)
	}
	bufs := map[string]any{"x": x, "w": w, "xs": xs, "ws": ws, "y": y}
	if dynamic {
		bufs["tokens"] = []int32{int32(m)}
	}
	if err := lower.EvalBuffers(mod, grid, bufs); err != nil {
		t.Fatal(err)
	}
	for token := range m {
		for output := range n {
			var want float32
			for group := range k / 128 {
				var dot float32
				for i := group * 128; i < (group+1)*128; i++ {
					dot += cuda.E4M3frombits(x[token*k+i]) * cuda.E4M3frombits(w[output*k+i])
				}
				scale := xs[group*m+token] * ws[(output/128)*(k/128)+group]
				want = float32(math.FMA(float64(dot), float64(scale), float64(want)))
			}
			if got := y[token*n+output]; math.Float32bits(got) != math.Float32bits(want) {
				t.Fatalf("token %d output %d: got %v, want %v", token, output, got, want)
			}
		}
	}
	if storage[0] != 123 || storage[len(storage)-1] != -456 {
		t.Fatal("overwrote output guard")
	}
}

func TestBlockFP8RejectsShape(t *testing.T) {
	for _, p := range []prefill.BlockFP8{
		{Tokens: 63, Outputs: 16, Depth: 128},
		{Tokens: 64, Outputs: 0, Depth: 128},
		{Tokens: 64, Outputs: 16, Depth: 0},
		{Tokens: 64, Outputs: 16, Depth: 129},
		{Tokens: 64, Outputs: 65535*16 + 1, Depth: 128},
		{Tokens: (1<<24-1)*64 + 1, Outputs: 16, Depth: 128},
	} {
		if mod, err := p.Module(); mod != nil || err == nil {
			t.Errorf("%+v: got module %v and error %v, want rejection", p, mod, err)
		}
	}
}

// TestBlockFP8Assemble runs the compiler only. It never loads the cubin.
func TestBlockFP8Assemble(t *testing.T) {
	path := os.Getenv("TILEIR_FP8_PREFILL_ASSEMBLER")
	if path == "" {
		t.Skip("set TILEIR_FP8_PREFILL_ASSEMBLER for offline sm_121 compilation")
	}
	for _, tc := range shapes {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := tc.Compile(t.Context(), tileir.WithPath(path)); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestBlockFP8DynamicAssemble(t *testing.T) {
	path := os.Getenv("TILEIR_FP8_PREFILL_ASSEMBLER")
	if path == "" {
		t.Skip("set TILEIR_FP8_PREFILL_ASSEMBLER for offline sm_121 compilation")
	}
	for _, p := range []prefill.BlockFP8{
		{Tokens: 512, Outputs: 145, Depth: 256},
		{Tokens: 512, Outputs: 5120, Depth: 17408},
		{Tokens: 512, Outputs: 17408, Depth: 5120},
	} {
		t.Run(fmt.Sprintf("%dx%d", p.Outputs, p.Depth), func(t *testing.T) {
			if _, err := p.CompileDynamic(t.Context(), tileir.WithPath(path)); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestBlockFP8Panel(t *testing.T) {
	template := prefill.BlockFP8{Tokens: 512, Outputs: 145, Depth: 5120}
	mod, err := template.PanelModule()
	if err != nil {
		t.Fatal(err)
	}
	p := template
	p.Tokens = 277
	checkBlockFP8(t, p, mod, true, p.PanelGrid)
}
