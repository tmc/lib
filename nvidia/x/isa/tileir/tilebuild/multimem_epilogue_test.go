package tilebuild_test

import (
	"bytes"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

func TestBuildMultimemEpilogue(t *testing.T) {
	for _, tc := range []struct {
		name   string
		spec   tilebuild.MultimemEpilogueSpec
		want   []string
		forbid []string
	}{
		{
			name: "tp_allreduce_f32",
			spec: tilebuild.MultimemEpilogueSpec{
				Name:     "tp_allreduce_f32",
				Elements: 256,
				TileSize: 16,
				Mode:     tilebuild.MultimemEpilogueAllReduce,
			},
			want:   []string{"cuda_tile.multimem_load_reduce_view_tko", "cuda_tile.store_view_tko"},
			forbid: []string{"cuda_tile.multimem_store_view_tko"},
		},
		{
			name: "tp_allreduce_residual_bf16",
			spec: tilebuild.MultimemEpilogueSpec{
				Name:        "tp_allreduce_residual_bf16",
				Elements:    256,
				TileSize:    16,
				ElementType: tileir.BFloat16,
				Residual:    true,
				Mode:        tilebuild.MultimemEpilogueAllReduce,
			},
			want:   []string{"cuda_tile.multimem_load_reduce_view_tko", "cuda_tile.addf", "cuda_tile.store_view_tko"},
			forbid: []string{"cuda_tile.multimem_store_view_tko"},
		},
		{
			name: "ep_partial_reduce_f32",
			spec: tilebuild.MultimemEpilogueSpec{
				Name:     "ep_partial_reduce_f32",
				Elements: 512,
				TileSize: 32,
				Mode:     tilebuild.MultimemEpiloguePartialReduce,
			},
			want: []string{"cuda_tile.load_view_tko", "cuda_tile.multimem_reduce_view_tko"},
		},
		{
			name: "ep_partial_reduce_residual_f16",
			spec: tilebuild.MultimemEpilogueSpec{
				Name:        "ep_partial_reduce_residual_f16",
				Elements:    512,
				TileSize:    32,
				ElementType: tileir.Float16,
				Residual:    true,
				Mode:        tilebuild.MultimemEpiloguePartialReduce,
			},
			want: []string{"cuda_tile.load_view_tko", "cuda_tile.addf", "cuda_tile.multimem_reduce_view_tko"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, err := tilebuild.BuildMultimemEpilogue(tc.spec)
			if err != nil {
				t.Fatalf("BuildMultimemEpilogue: %v", err)
			}
			text := m.String()
			for _, op := range tc.want {
				if !strings.Contains(text, op) {
					t.Errorf("module missing %s:\n%s", op, text)
				}
			}
			for _, op := range tc.forbid {
				if strings.Contains(text, op) {
					t.Errorf("module unexpectedly contains %s:\n%s", op, text)
				}
			}
			// Verify 0 unsynchronized read/write hazards and 0 shape errors.
			hazards, shapeErrs := m.Verify()
			if len(shapeErrs) != 0 {
				t.Fatalf("got shapeErrs=%v, want 0", shapeErrs)
			}
			for _, h := range hazards {
				if h.Kind == tileir.HazardUnsynchronizedRead || h.Kind == tileir.HazardUnsynchronizedWrite {
					t.Fatalf("unexpected sync hazard: %v", h)
				}
			}
			// Target checks: sm_100/sm_103/sm_107 at 13.5 pass; sm_121 and 13.4 fail.
			for _, arch := range fabricSMs {
				if err := m.CheckTarget(tileir.Target{Version: v135, Arch: arch}); err != nil {
					t.Errorf("CheckTarget(%s, 13.5): %v", arch, err)
				}
			}
			if err := m.CheckTarget(tileir.Target{Version: v135, Arch: "sm_121"}); err == nil {
				t.Error("CheckTarget(sm_121, 13.5) succeeded, want error")
			}
			if err := m.CheckTarget(tileir.Target{Version: v134, Arch: "sm_100"}); err == nil {
				t.Error("CheckTarget(sm_100, 13.4) succeeded, want error")
			}
			// Bytecode round-trip and text parse round-trip.
			code, err := m.EncodeBytecodeVersion(v135)
			if err != nil {
				t.Fatalf("EncodeBytecodeVersion: %v", err)
			}
			dec, err := tileir.DecodeBytecodeBytes(code)
			if err != nil || dec.Functions[0].BodyDecodeError != nil {
				t.Fatalf("DecodeBytecodeBytes: %v, %v", err, dec.Functions[0].BodyDecodeError)
			}
			again, err := dec.ToModule().EncodeBytecodeVersion(v135)
			if err != nil || !bytes.Equal(code, again) {
				t.Fatalf("round-trip bytecode mismatch: %v", err)
			}
			parsed, err := tileir.ParseString(text)
			if err != nil {
				t.Fatalf("ParseString: %v", err)
			}
			pcode, err := parsed.EncodeBytecodeVersion(v135)
			if err != nil || !bytes.Equal(code, pcode) {
				t.Fatalf("parsed bytecode mismatch: %v", err)
			}
		})
	}
}

func TestBuildMultimemEpilogueSyncNegativeControl(t *testing.T) {
	m, err := tilebuild.BuildMultimemEpilogue(tilebuild.MultimemEpilogueSpec{
		Name:     "tp_allreduce_broken",
		Elements: 256,
		TileSize: 16,
		Mode:     tilebuild.MultimemEpilogueAllReduce,
	})
	if err != nil {
		t.Fatal(err)
	}
	// Replace the store_view_tko token operand with the initial %tok_0 so it
	// breaks the token chain from multimem_load_reduce_view_tko.
	var loadTok string
	for _, op := range m.Functions[0].Operations {
		if op.OpCode == "cuda_tile.multimem_load_reduce_view_tko" {
			loadTok = op.Results[1]
		}
		if op.OpCode == "cuda_tile.store_view_tko" {
			op.Operands[len(op.Operands)-1] = "%tok_0"
		}
	}
	if loadTok == "" {
		t.Fatal("missing multimem_load_reduce_view_tko result token")
	}
	hazards, _ := m.Verify()
	found := false
	for _, h := range hazards {
		if h.Kind == tileir.HazardUnconsumedToken && strings.Contains(h.Message, loadTok) {
			found = true
		}
	}
	if !found {
		t.Fatalf("broken token chain: got hazards %v, want HazardUnconsumedToken for %s", hazards, loadTok)
	}
}

func TestBuildMultimemEpilogueErrors(t *testing.T) {
	for _, tc := range []struct {
		name string
		spec tilebuild.MultimemEpilogueSpec
	}{
		{"empty_name", tilebuild.MultimemEpilogueSpec{Elements: 64, TileSize: 16, Mode: tilebuild.MultimemEpilogueAllReduce}},
		{"non_divisible", tilebuild.MultimemEpilogueSpec{Name: "k", Elements: 65, TileSize: 16, Mode: tilebuild.MultimemEpilogueAllReduce}},
		{"zero_tile", tilebuild.MultimemEpilogueSpec{Name: "k", Elements: 64, TileSize: 0, Mode: tilebuild.MultimemEpilogueAllReduce}},
		{"bad_mode", tilebuild.MultimemEpilogueSpec{Name: "k", Elements: 64, TileSize: 16}},
		{"int_residual", tilebuild.MultimemEpilogueSpec{Name: "k", Elements: 64, TileSize: 16, ElementType: tileir.Int32, Residual: true, Mode: tilebuild.MultimemEpilogueAllReduce}},
		{"bad_reduction", tilebuild.MultimemEpilogueSpec{Name: "k", Elements: 64, TileSize: 16, Reduction: "mul", Mode: tilebuild.MultimemEpilogueAllReduce}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := tilebuild.BuildMultimemEpilogue(tc.spec); err == nil {
				t.Fatalf("expected error for %s", tc.name)
			}
		})
	}
}

// emulateMultimemModule interprets a 1D Tile IR multimem epilogue module across
// multiple ranks in the caller-specified rankOrder (simulating arbitrary rank
// skew, e.g. a fast rank completing all blocks before a slow rank begins).
// mcRanks[r] backs the multicast view on rank r; unicast[param][r] backs each
// unicast pointer parameter on rank r.
func emulateMultimemModule(
	t *testing.T,
	m *tileir.Module,
	elements, tileSize int,
	rankOrder []int,
	mcRanks [][]float32,
	unicast map[string][][]float32,
) {
	t.Helper()
	if len(m.Functions) != 1 {
		t.Fatalf("emulate: got %d functions, want 1", len(m.Functions))
	}
	fn := m.Functions[0]
	numRanks := len(mcRanks)
	grid := elements / tileSize

	type viewInfo struct {
		param     string
		multicast bool
		tileSize  int
	}

	for _, rank := range rankOrder {
		for bx := range grid {
			views := make(map[string]viewInfo)
			tiles := make(map[string][]float32)
			scalars := make(map[string]int)

			for _, op := range fn.Operations {
				switch op.OpCode {
				case "cuda_tile.make_token", "cuda_tile.join_tokens":
					// Ordering token only.
				case "cuda_tile.get_tile_block_id":
					scalars[op.Results[0]] = bx
					scalars[op.Results[1]] = 0
					scalars[op.Results[2]] = 0
				case "cuda_tile.make_tensor_view":
					tv := op.TypeVal.(*tileir.TensorViewType)
					views[op.Results[0]] = viewInfo{
						param:     op.Operands[0],
						multicast: tv.Attr == "multicast",
					}
				case "cuda_tile.make_partition_view":
					pv := op.TypeVal.(*tileir.PartitionViewType)
					base := views[op.Operands[0]]
					base.tileSize = int(pv.TileShape[0])
					views[op.Results[0]] = base
				case "cuda_tile.multimem_load_reduce_view_tko":
					v := views[op.Operands[0]]
					if !v.multicast {
						t.Fatalf("multimem_load_reduce on non-multicast view %s", op.Operands[0])
					}
					idx := scalars[op.Operands[1]]
					off := idx * v.tileSize
					out := make([]float32, v.tileSize)
					for j := range v.tileSize {
						var sum float32
						for r := range numRanks {
							sum += mcRanks[r][off+j]
						}
						out[j] = sum
					}
					tiles[op.Results[0]] = out
				case "cuda_tile.multimem_store_view_tko":
					v := views[op.Operands[0]]
					if !v.multicast {
						t.Fatalf("multimem_store on non-multicast view %s", op.Operands[0])
					}
					val := tiles[op.Operands[1]]
					idx := scalars[op.Operands[2]]
					off := idx * v.tileSize
					// Multicast store broadcasts to every rank's backing memory.
					for r := range numRanks {
						copy(mcRanks[r][off:off+v.tileSize], val)
					}
				case "cuda_tile.multimem_reduce_view_tko":
					v := views[op.Operands[0]]
					if !v.multicast {
						t.Fatalf("multimem_reduce on non-multicast view %s", op.Operands[0])
					}
					val := tiles[op.Operands[1]]
					idx := scalars[op.Operands[2]]
					off := idx * v.tileSize
					// Multicast atomic reduction adds into every rank's backing memory.
					for r := range numRanks {
						for j := range v.tileSize {
							mcRanks[r][off+j] += val[j]
						}
					}
				case "cuda_tile.load_view_tko":
					v := views[op.Operands[0]]
					if v.multicast {
						t.Fatalf("load_view on multicast view %s", op.Operands[0])
					}
					idx := scalars[op.Operands[1]]
					off := idx * v.tileSize
					buf := unicast[v.param][rank]
					out := make([]float32, v.tileSize)
					copy(out, buf[off:off+v.tileSize])
					tiles[op.Results[0]] = out
				case "cuda_tile.store_view_tko":
					val := tiles[op.Operands[0]]
					v := views[op.Operands[1]]
					if v.multicast {
						t.Fatalf("store_view on multicast view %s", op.Operands[1])
					}
					idx := scalars[op.Operands[2]]
					off := idx * v.tileSize
					buf := unicast[v.param][rank]
					copy(buf[off:off+v.tileSize], val)
				case "cuda_tile.addf":
					lhs := tiles[op.Operands[0]]
					rhs := tiles[op.Operands[1]]
					out := make([]float32, len(lhs))
					for j := range lhs {
						out[j] = lhs[j] + rhs[j]
					}
					tiles[op.Results[0]] = out
				case "cuda_tile.return":
					// Done.
				default:
					t.Fatalf("unsupported opcode in multimem emulator: %s", op.OpCode)
				}
			}
		}
	}
}

// buildInPlaceMultimemStoreRace constructs the buggy in-place AllReduce pattern
// (multimem_load_reduce followed by multimem_store on the SAME multicast view
// without a rank partition or cross-rank barrier) as a negative control.
func buildInPlaceMultimemStoreRace(elements, tileSize int64) *tileir.Module {
	mcViewTy := &tileir.TensorViewType{
		Shape:       []int64{elements},
		Strides:     []int64{1},
		ElementType: tileir.Float32,
		Attr:        "multicast",
	}
	mcPartTy := &tileir.PartitionViewType{TileShape: []int64{tileSize}, View: mcViewTy}
	var b tilebuild.Builder
	tok := b.MakeToken()
	bx, _, _ := b.BlockID()
	mcView := b.MakePartitionView(b.MakeTensorView("%mc", mcViewTy, nil), mcPartTy)
	val, tok := b.MultimemLoadReduce(tilebuild.Ordering{Semantics: "acquire", Scope: "sys"}, "add", mcView, mcPartTy, []string{bx}, tok)
	_ = b.MultimemStore(tilebuild.Ordering{Semantics: "release", Scope: "sys"}, mcView, val, []string{bx}, tok)
	b.Return()
	return &tileir.Module{
		Name: "inplace_race_mod",
		Functions: []*tileir.Function{{
			Name:       "inplace_race",
			Entry:      true,
			Params:     []*tileir.Param{tilebuild.Param("%mc", tileir.NewTile(nil, &tileir.PointerType{Pointee: tileir.Float32, Attr: "multicast"}))},
			Operations: b.Ops(),
		}},
	}
}

func TestBuildMultimemEpilogueMultiRankSkew(t *testing.T) {
	const (
		numRanks = 4
		elements = 64
		tileSize = 16
	)

	makePartials := func() ([][]float32, []float32) {
		mc := make([][]float32, numRanks)
		wantSum := make([]float32, elements)
		for r := range numRanks {
			mc[r] = make([]float32, elements)
			for i := range elements {
				v := float32(r+1) + float32(i)*0.25
				mc[r][i] = v
				wantSum[i] += v
			}
		}
		return mc, wantSum
	}

	skewSchedules := []struct {
		name  string
		order []int
	}{
		{"fast_rank0_first", []int{0, 1, 2, 3}},
		{"fast_rank3_first", []int{3, 2, 1, 0}},
		{"mixed_skew", []int{2, 0, 3, 1}},
	}

	t.Run("allreduce_unicast_out_race_free", func(t *testing.T) {
		for _, residual := range []bool{false, true} {
			for _, sched := range skewSchedules {
				name := sched.name
				if residual {
					name += "_residual"
				}
				t.Run(name, func(t *testing.T) {
					m, err := tilebuild.BuildMultimemEpilogue(tilebuild.MultimemEpilogueSpec{
						Name:     "tp_allreduce_skew",
						Elements: elements,
						TileSize: tileSize,
						Residual: residual,
						Mode:     tilebuild.MultimemEpilogueAllReduce,
					})
					if err != nil {
						t.Fatalf("BuildMultimemEpilogue: %v", err)
					}
					mcRanks, wantSum := makePartials()
					origMC := make([][]float32, numRanks)
					outRanks := make([][]float32, numRanks)
					resRanks := make([][]float32, numRanks)
					for r := range numRanks {
						origMC[r] = append([]float32(nil), mcRanks[r]...)
						outRanks[r] = make([]float32, elements)
						resRanks[r] = make([]float32, elements)
						for i := range elements {
							resRanks[r][i] = float32(100*(r+1)) + float32(i)*0.5
						}
					}
					unicast := map[string][][]float32{"%out": outRanks}
					if residual {
						unicast["%residual"] = resRanks
					}

					emulateMultimemModule(t, m, elements, tileSize, sched.order, mcRanks, unicast)

					for r := range numRanks {
						for i := range elements {
							// %mc must remain untouched (read-only input).
							if math.Float32bits(mcRanks[r][i]) != math.Float32bits(origMC[r][i]) {
								t.Fatalf("rank %d mc[%d] mutated: got %g, want %g", r, i, mcRanks[r][i], origMC[r][i])
							}
							want := wantSum[i]
							if residual {
								want += resRanks[r][i]
							}
							if math.Float32bits(outRanks[r][i]) != math.Float32bits(want) {
								t.Fatalf("rank %d out[%d] = %g, want %g", r, i, outRanks[r][i], want)
							}
						}
					}
				})
			}
		}
	})

	t.Run("inplace_multimem_store_race_negative_control", func(t *testing.T) {
		// Reproduces the old in-place multicast store bug: rank 0 reduces and
		// broadcasts into %mc before rank 1..3 reduce, corrupting every
		// subsequent rank's reduction by a factor of numRanks per rank.
		buggy := buildInPlaceMultimemStoreRace(elements, tileSize)
		mcRanks, wantSum := makePartials()
		emulateMultimemModule(t, buggy, elements, tileSize, []int{0, 1, 2, 3}, mcRanks, nil)

		// After 4 skewed ranks execute in-place load_reduce + multimem_store on
		// the same multicast view, each element is inflated by 4^3 = 64x.
		if math.Float32bits(mcRanks[0][0]) == math.Float32bits(wantSum[0]) {
			t.Fatalf("expected in-place multicast store race to corrupt result, but got exact match %g", mcRanks[0][0])
		}
		wantCorrupted := wantSum[0] * 64
		if math.Float32bits(mcRanks[0][0]) != math.Float32bits(wantCorrupted) {
			t.Fatalf("in-place race mc[0][0] = %g, want corrupted %g (64 * %g)", mcRanks[0][0], wantCorrupted, wantSum[0])
		}
	})

	t.Run("partial_reduce_skewed_ranks", func(t *testing.T) {
		for _, residual := range []bool{false, true} {
			for _, sched := range skewSchedules {
				name := sched.name
				if residual {
					name += "_residual"
				}
				t.Run(name, func(t *testing.T) {
					m, err := tilebuild.BuildMultimemEpilogue(tilebuild.MultimemEpilogueSpec{
						Name:     "ep_partial_skew",
						Elements: elements,
						TileSize: tileSize,
						Residual: residual,
						Mode:     tilebuild.MultimemEpiloguePartialReduce,
					})
					if err != nil {
						t.Fatalf("BuildMultimemEpilogue: %v", err)
					}
					partRanks, wantSum := makePartials()
					mcRanks := make([][]float32, numRanks)
					resRanks := make([][]float32, numRanks)
					for r := range numRanks {
						mcRanks[r] = make([]float32, elements) // zero-initialized per contract
						resRanks[r] = make([]float32, elements)
						for i := range elements {
							resRanks[r][i] = float32(r+1) * 0.5
							if residual {
								wantSum[i] += resRanks[r][i]
							}
						}
					}
					unicast := map[string][][]float32{"%partial": partRanks}
					if residual {
						unicast["%residual"] = resRanks
					}

					emulateMultimemModule(t, m, elements, tileSize, sched.order, mcRanks, unicast)

					for r := range numRanks {
						for i := range elements {
							if math.Float32bits(mcRanks[r][i]) != math.Float32bits(wantSum[i]) {
								t.Fatalf("rank %d mc[%d] = %g, want %g", r, i, mcRanks[r][i], wantSum[i])
							}
						}
					}
				})
			}
		}
	})
}
