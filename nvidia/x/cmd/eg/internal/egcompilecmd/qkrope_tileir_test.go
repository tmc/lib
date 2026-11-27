package egcompilecmd

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/ir/lower"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func TestQKRoPETileIRComposition(t *testing.T) {
	raw, err := os.ReadFile("testdata/llama-3.2-1b-instruct.facts.json")
	if err != nil {
		t.Fatal(err)
	}
	facts, err := graph.Decode(bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	// Keep the fixture's real rotary parameters but shrink the dense
	// projections so the host interpreter can execute every output lane.
	const hidden, dim = 256, 64
	facts.Hidden = hidden
	facts.Layers = facts.Layers[:1]
	facts.Layers[0].Heads, facts.Layers[0].KVHeads = 1, 1
	raw, err = json.Marshal(facts)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	factPath, out := filepath.Join(dir, "facts.json"), filepath.Join(dir, "out")
	if err := os.WriteFile(factPath, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	args := []string{"qk-rope", "-facts", factPath, "-positions", "7,37", "-tileir"}
	for _, mode := range []string{"-aot-out", "-aot-check"} {
		var stderr bytes.Buffer
		if status := run(append(args, mode, out), &bytes.Buffer{}, &stderr); status != 0 {
			t.Fatalf("%s status %d: %s", mode, status, &stderr)
		}
	}
	stale := filepath.Join(out, "q-kernel999.tileir")
	if err := os.WriteFile(stale, []byte("stale"), 0o644); err != nil {
		t.Fatal(err)
	}
	var stderr bytes.Buffer
	if status := run(append(args, "-aot-check", out), &bytes.Buffer{}, &stderr); status != 1 || !strings.Contains(stderr.String(), "q-kernel999.tileir") {
		t.Fatalf("stale staged module returned status %d: %s", status, &stderr)
	}

	read := func(name string) []byte {
		t.Helper()
		data, err := os.ReadFile(filepath.Join(out, name))
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	var receipt qkRoPEReceipt
	if err := json.Unmarshal(read("stage.json"), &receipt); err != nil {
		t.Fatal(err)
	}
	xAt := func(row, col int) float32 { return float32(1+row*3+col%5) / 8 }
	wAt := func(col int) float32 { return float32(col%7 + 1) }
	inv := lower.InverseFrequencies(*facts.Layers[0].RoPE)
	for _, stage := range receipt.Stages {
		t.Run(stage.Name, func(t *testing.T) {
			if len(stage.TileIR) < 2 || len(stage.Weights) != 1 {
				t.Fatalf("missing projection, rotary operations or weight bindings: %+v", stage)
			}
			bufs := make(map[string]any)
			x := make([]uint16, len(receipt.Positions)*hidden)
			for i := range x {
				x[i] = cuda.BF16bits(xAt(i/hidden, i%hidden))
			}
			bufs["attn_norm"] = x
			w := stage.Weights[0]
			weights := make([]uint16, dim*hidden)
			for packed := range dim {
				source := w.Interleave.Source(packed)
				weights[packed*hidden+source] = cuda.BF16bits(wAt(source))
			}
			bufs[w.Leaf] = weights
			for _, name := range stage.Tables {
				raw := read(name)
				floats := make([]float32, len(raw)/4)
				for i := range floats {
					floats[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
				}
				bufs[strings.TrimSuffix(name, ".f32le")] = floats
			}
			for _, tensor := range append(stage.Temporaries, stage.Output) {
				count := 1
				for _, n := range tensor.Shape {
					count *= n
				}
				switch tensor.DType {
				case lower.F32:
					bufs[tensor.Name] = make([]float32, count)
				case lower.BF16:
					bufs[tensor.Name] = make([]uint16, count)
				default:
					t.Fatalf("unexpected stage dtype %v", tensor.DType)
				}
			}
			for _, launch := range stage.TileIR {
				mod, err := tileir.ParseBytes(read(launch.File))
				if err != nil {
					t.Fatal(err)
				}
				if mod.Functions[0].Name != launch.Entry {
					t.Fatalf("Tile IR entry %q does not match receipt %q", mod.Functions[0].Name, launch.Entry)
				}
				args := make(map[string]any, len(launch.Bindings))
				for i, bind := range launch.Bindings {
					buf, ok := bufs[bind.Tensor]
					if !ok || mod.Functions[0].Params[i].Name != bind.Parameter {
						t.Fatalf("bad binding %+v", bind)
					}
					args[strings.TrimPrefix(bind.Parameter, "%")] = buf
				}
				if err := lower.EvalBuffers(mod, launch.Grid, args); err != nil {
					t.Fatalf("evaluate %s: %v", launch.File, err)
				}
			}
			got := bufs[stage.Output.Name].([]float32)
			for row, pos := range receipt.Positions {
				for i := range dim / 2 {
					a, b := i, i+dim/2
					x0, x1 := xAt(row, a)*wAt(a), xAt(row, b)*wAt(b)
					angle := float64(pos) * inv[i]
					cs, sn := float32(math.Cos(angle)), float32(math.Sin(angle))
					want := []float32{x0*cs - x1*sn, x1*cs + x0*sn}
					for lane, v := range want {
						col := 2*i + lane
						if diff := math.Abs(float64(got[row*dim+col] - v)); diff > 1e-6 || math.IsNaN(diff) {
							t.Fatalf("position %d column %d: got %g want %g", pos, col, got[row*dim+col], v)
						}
					}
				}
			}
		})
	}
}
