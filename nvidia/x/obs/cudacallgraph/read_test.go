package cudacallgraph

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

const tileSource = `cuda_tile.module @m {
cuda_tile.entry @copy(%a: tile<ptr<f32>>) {
  %x = cuda_tile.load_ptr_tko %a : tile<16xf32> loc("source.py":7:2)
  cuda_tile.return
}
}
`

func TestTileIR(t *testing.T) {
	for _, binary := range []bool{false, true} {
		t.Run(map[bool]string{false: "text", true: "bytecode"}[binary], func(t *testing.T) {
			data := []byte(tileSource)
			name := "copy.mlir"
			if binary {
				m, err := tileir.ParseBytes(data)
				if err != nil {
					t.Fatal(err)
				}
				m.Functions[0].Operations = []*tileir.Operation{{OpCode: "cuda_tile.return"}}
				m.Functions[0].Blocks = nil
				m.Functions[0].Params = nil
				data, err = m.EncodeBytecode()
				if err != nil {
					t.Fatal(err)
				}
				name = "copy.tilebc"
			}
			g, err := Read(name, bytes.NewReader(data))
			if err != nil {
				t.Fatal(err)
			}
			if len(g.Kernels) != 1 {
				t.Fatalf("got %d functions", len(g.Kernels))
			}
			k := g.Kernels[0]
			if k.TileIR == nil || k.PTX != nil || !k.Entry {
				t.Fatalf("Tile IR path = %+v", k)
			}
			fn := k.TileIR.Function
			if fn.Name != "copy" || !binary && fn.Params[0].Type != "tile<ptr<f32>>" {
				t.Fatalf("function = %+v", fn)
			}
			if !binary {
				op := fn.AllOperations()[0]
				if op.Type != "tile<16xf32>" || op.Loc.File != "source.py" || op.Loc.Line != 7 {
					t.Fatalf("lost shape or source location: %+v", op)
				}
			}
		})
	}
}

func TestCUDAIgnoresCommentsAndStrings(t *testing.T) {
	src := `// __global__ void fake() {}
const char *s = "__global__ void fake2() {}";
/* __global__ void fake3() {} */
__global__ void real(float *a) { a[0] = 1; }
`
	g, err := Read("kernel.cu", strings.NewReader(src))
	if err != nil {
		t.Fatal(err)
	}
	if len(g.Kernels) != 1 || g.Kernels[0].Name != "real" || g.Kernels[0].Pos.Line != 4 {
		t.Fatalf("kernels = %+v", g.Kernels)
	}
}

func TestPTXCalls(t *testing.T) {
	src := `.version 8.0
.target sm_90
.address_size 64
.func helper() { ret; }
.visible .entry k() {
call helper, ();
ret;
}
`
	g, err := Read("k.ptx", strings.NewReader(src))
	if err != nil {
		t.Fatal(err)
	}
	if len(g.Kernels) != 2 || len(g.Edges) != 1 {
		t.Fatalf("functions=%d edges=%+v", len(g.Kernels), g.Edges)
	}
	if g.Edges[0].From != g.Kernels[1].ID || g.Edges[0].To != g.Kernels[0].ID {
		t.Fatalf("edge = %+v", g.Edges[0])
	}
}

func TestArtifactIdentity(t *testing.T) {
	a, err := Read("a.cu", strings.NewReader("__global__ void k() { int a = 1; }"))
	if err != nil {
		t.Fatal(err)
	}
	b, err := Read("b.cu", strings.NewReader("__global__ void k() { int a = 2; }"))
	if err != nil {
		t.Fatal(err)
	}
	if err := a.Merge(b); err != nil {
		t.Fatal(err)
	}
	if len(a.Kernels) != 2 || a.Kernels[0].ID == a.Kernels[1].ID {
		t.Fatal("same-name kernels in distinct artifacts were conflated")
	}
	var encoded bytes.Buffer
	if err := a.WriteJSON(&encoded); err != nil {
		t.Fatal(err)
	}
	var decoded Graph
	if err := json.Unmarshal(encoded.Bytes(), &decoded); err != nil {
		t.Fatal(err)
	}
	if len(decoded.Kernels) != 2 {
		t.Fatal("JSON lost kernels")
	}
	copy := *b.Kernels[0]
	b.Kernels[0] = &copy
	b.Kernels[0].Name = "changed"
	if err := a.Merge(b); err == nil {
		t.Fatal("conflicting ID accepted")
	}
	if len(a.Kernels) != 2 {
		t.Fatal("failed merge changed receiver")
	}
}

func TestExistingArtifacts(t *testing.T) {
	for _, name := range []string{
		"../../isa/sass/testdata/mnemonics/sm_121a.sass",
		"../../isa/sass/testdata/align/align.cubin.hex",
	} {
		t.Run(name, func(t *testing.T) {
			g, err := ReadFile(name)
			if err != nil {
				t.Fatal(err)
			}
			if len(g.Kernels) == 0 {
				t.Fatal("no kernels")
			}
			if strings.HasSuffix(name, ".sass") {
				if g.Kernels[0].SASS == nil || g.Kernels[0].SASS.CFG == nil {
					t.Fatal("SASS listing has no CFG")
				}
			} else {
				for _, k := range g.Kernels {
					if k.Cubin == nil || k.Cubin.TextBytes == 0 {
						t.Fatalf("missing cubin facts: %+v", k)
					}
				}
			}
		})
	}
}

func TestReadErrors(t *testing.T) {
	for _, tt := range []struct{ name, text string }{
		{"bad.txt", ""}, {"bad.mlir", "not IR"}, {"bad.cubin", "broken"}, {"bad.cubin.hex", "xx"}, {"bad.cu", "__global__ void k() {"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := Read(tt.name, strings.NewReader(tt.text)); err == nil {
				t.Fatal("accepted malformed input")
			}
		})
	}
}
