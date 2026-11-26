package tilebuild_test

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/lower"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// FuzzGeneratedExecution compares host-observable output across Tile IR
// representations and independently checks that outputs are fully overwritten.
func FuzzGeneratedExecution(f *testing.F) {
	f.Add([]byte{})
	for seed := uint64(1); seed <= 16; seed++ {
		rng := rand.New(rand.NewPCG(seed, seed*17+3))
		var tape [128]byte
		for i := 0; i < len(tape); i += 8 {
			binary.LittleEndian.PutUint64(tape[i:], rng.Uint64())
		}
		f.Add(tape[:])
	}
	f.Fuzz(func(t *testing.T, tape []byte) {
		if len(tape) > 4096 {
			t.Skip("tape exceeds the replay bound")
		}
		p := tilebuild.GenerateProgram(tilebuild.NewBytesTape(tape), tilebuild.FuzzConfig{})
		text, err := tileir.ParseString(p.Module.String())
		if err != nil {
			t.Fatalf("tape %x: parse: %v", tape, err)
		}
		code, err := p.Module.EncodeBytecode()
		if err != nil {
			t.Fatalf("tape %x: encode: %v", tape, err)
		}
		decoded, err := tileir.DecodeBytecodeBytes(code)
		if err != nil {
			t.Fatalf("tape %x: decode: %v", tape, err)
		}
		for _, fn := range decoded.Functions {
			if fn.BodyDecodeError != nil {
				t.Fatalf("tape %x: decode body: %v", tape, fn.BodyDecodeError)
			}
		}
		want, err := generatedOutputs(p, p.Module, 0)
		if err != nil {
			t.Fatalf("tape %x: evaluate original: %v", tape, err)
		}
		for _, arm := range []struct {
			name string
			mod  *tileir.Module
		}{
			{"original with different initial outputs", p.Module},
			{"text", text},
			{"bytecode", decoded.ToModule()},
		} {
			got, err := generatedOutputs(p, arm.mod, 1)
			if err != nil {
				t.Fatalf("tape %x: evaluate %s: %v", tape, arm.name, err)
			}
			if err := compareGeneratedOutputs(p, want, got); err != nil {
				t.Fatalf("tape %x: %s: %v", tape, arm.name, err)
			}
		}
	})
}

// TestGeneratedExecutionDetectsDroppedStore is a negative control. The mutant
// still executes through the real host evaluator and leaves an output untouched.
func TestGeneratedExecutionDetectsDroppedStore(t *testing.T) {
	p := tilebuild.GenerateProgram(tilebuild.NewBytesTape(nil), tilebuild.FuzzConfig{})
	want, err := generatedOutputs(p, p.Module, 0)
	if err != nil {
		t.Fatal(err)
	}
	fn := p.Module.Functions[0]
	lastStore := len(fn.Operations) - 2 // final store, just before return
	if fn.Operations[lastStore].OpCode != "cuda_tile.store_view_tko" {
		t.Fatal("generator no longer ends with a store followed by return")
	}
	fn.Operations = append(fn.Operations[:lastStore], fn.Operations[lastStore+1:]...)
	got, err := generatedOutputs(p, p.Module, 1)
	if err != nil {
		t.Fatalf("mutant must execute successfully: %v", err)
	}
	if err := compareGeneratedOutputs(p, want, got); err == nil || !strings.Contains(err.Error(), "out_i[") {
		t.Fatalf("want a discrepancy in the dropped output, got %v", err)
	}
}

func generatedOutputs(p *tilebuild.GeneratedProgram, mod *tileir.Module, initial int32) (map[string][]uint32, error) {
	bufs := makeTestBuffers(p)
	for _, param := range p.Params {
		if !param.Output {
			continue
		}
		switch buf := bufs[param.Name].(type) {
		case []float32:
			for i := range buf {
				buf[i] = float32(initial)
			}
		case []int32:
			for i := range buf {
				buf[i] = initial
			}
		default:
			return nil, fmt.Errorf("unsupported output %q type %T", param.Name, buf)
		}
	}
	// The bytecode decoder reconstructs parameter names. Bind each
	// buffer by ABI position while keeping the generator's names for reports.
	if mod == nil || len(mod.Functions) != 1 || len(mod.Functions[0].Params) != len(p.Params) {
		return nil, fmt.Errorf("entry parameter count changed")
	}
	bindings := make(map[string]any, len(bufs))
	for i, param := range mod.Functions[0].Params {
		name := strings.TrimPrefix(param.Name, "%")
		if _, ok := bindings[name]; ok {
			return nil, fmt.Errorf("duplicate entry parameter %q", name)
		}
		bindings[name] = bufs[p.Params[i].Name]
	}
	if err := lower.EvalBuffers(mod, p.Grid, bindings); err != nil {
		return nil, err
	}
	out := make(map[string][]uint32)
	for _, param := range p.Params {
		if !param.Output {
			continue
		}
		words := make([]uint32, param.Elements)
		switch buf := bufs[param.Name].(type) {
		case []float32:
			for i, v := range buf {
				words[i] = math.Float32bits(v)
			}
		case []int32:
			for i, v := range buf {
				words[i] = uint32(v)
			}
		}
		out[param.Name] = words
	}
	return out, nil
}

func compareGeneratedOutputs(p *tilebuild.GeneratedProgram, want, got map[string][]uint32) error {
	for _, param := range p.Params {
		if !param.Output {
			continue
		}
		w, g := want[param.Name], got[param.Name]
		if len(w) != param.Elements || len(g) != param.Elements {
			return fmt.Errorf("%s: want %d elements, reference has %d, candidate has %d", param.Name, param.Elements, len(w), len(g))
		}
		for i := range w {
			if w[i] != g[i] {
				return fmt.Errorf("%s[%d]: reference %#08x, candidate %#08x", param.Name, i, w[i], g[i])
			}
		}
	}
	return nil
}
