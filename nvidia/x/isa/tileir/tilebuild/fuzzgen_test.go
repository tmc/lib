package tilebuild_test

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/lower"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

func TestGenerateProgramCorpus(t *testing.T) {
	var (
		saw1D         bool
		saw2D         bool
		sawFor        bool
		sawJoinTokens bool
		sawLoadView   bool
		sawStoreView  bool
	)

	for seed := range 32 {
		var data []byte
		if seed > 0 {
			rng := rand.New(rand.NewPCG(uint64(seed), uint64(seed*17+3)))
			data = make([]byte, 128)
			for i := 0; i < len(data); i += 8 {
				binary.LittleEndian.PutUint64(data[i:], rng.Uint64())
			}
		}

		prog := tilebuild.GenerateProgram(tilebuild.NewBytesTape(data), tilebuild.FuzzConfig{})
		mod := prog.Module

		if err := mod.CheckOpTable(); err != nil {
			t.Fatalf("seed %d: CheckOpTable: %v\n%s", seed, err, mod)
		}
		if _, shapes := mod.Verify(); len(shapes) != 0 {
			t.Fatalf("seed %d: Verify shape errors: %v\n%s", seed, shapes, mod)
		}

		bc, err := mod.EncodeBytecode()
		if err != nil {
			t.Fatalf("seed %d: EncodeBytecode: %v\n%s", seed, err, mod)
		}
		bm, err := tileir.DecodeBytecodeBytes(bc)
		if err != nil {
			t.Fatalf("seed %d: DecodeBytecodeBytes: %v", seed, err)
		}
		if bm.Functions[0].BodyDecodeError != nil {
			t.Fatalf("seed %d: BodyDecodeError: %v", seed, bm.Functions[0].BodyDecodeError)
		}
		reenc, err := bm.ToModule().EncodeBytecode()
		if err != nil || !bytes.Equal(bc, reenc) {
			t.Fatalf("seed %d: decode->encode mismatch: err=%v", seed, err)
		}

		text := mod.String()
		parsed, err := tileir.ParseString(text)
		if err != nil {
			t.Fatalf("seed %d: ParseString: %v\n%s", seed, err, text)
		}
		parsedBC, err := parsed.EncodeBytecode()
		if err != nil || !bytes.Equal(bc, parsedBC) {
			t.Fatalf("seed %d: print->parse->encode mismatch: err=%v\n%s", seed, err, text)
		}

		bufs := makeTestBuffers(prog)
		if err := lower.EvalBuffers(mod, prog.Grid, bufs); err != nil {
			t.Fatalf("seed %d: EvalBuffers: %v\n%s", seed, err, text)
		}

		if len(prog.TileShape) == 1 {
			saw1D = true
		} else {
			saw2D = true
		}
		if strings.Contains(text, "cuda_tile.for") {
			sawFor = true
		}
		if strings.Contains(text, "cuda_tile.join_tokens") {
			sawJoinTokens = true
		}
		if strings.Contains(text, "cuda_tile.load_view_tko") {
			sawLoadView = true
		}
		if strings.Contains(text, "cuda_tile.store_view_tko") {
			sawStoreView = true
		}
	}

	if !saw1D || !saw2D {
		t.Errorf("expected both 1D and 2D tile shapes: saw1D=%v saw2D=%v", saw1D, saw2D)
	}
	if !sawFor || !sawJoinTokens || !sawLoadView || !sawStoreView {
		t.Errorf("missing expected ops: for=%v join_tokens=%v load_view=%v store_view=%v",
			sawFor, sawJoinTokens, sawLoadView, sawStoreView)
	}
}

func makeTestBuffers(prog *tilebuild.GeneratedProgram) map[string]any {
	bufs := make(map[string]any, len(prog.Params))
	for _, p := range prog.Params {
		switch p.ElementType.Kind() {
		case tileir.KindFloat32:
			s := make([]float32, p.Elements)
			if !p.Output {
				for i := range s {
					s[i] = float32(math.Sin(float64(i+1))) * 2.0
				}
			}
			bufs[p.Name] = s
		case tileir.KindInt32:
			s := make([]int32, p.Elements)
			if !p.Output {
				for i := range s {
					s[i] = int32((i*7 - 11) % 29)
				}
			}
			bufs[p.Name] = s
		}
	}
	return bufs
}
