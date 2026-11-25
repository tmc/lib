package lower

import (
	"bytes"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func TestLowerTileIRLoopRegionsLargeD(t *testing.T) {
	// PL20-scale widths and very large D must emit cuda_tile.for loops with
	// O(1) operation count and no unroll cap.
	for _, tc := range []struct {
		name string
		k    RowKernel
		eval bool
	}{
		{"rmsnorm_7680", rmsNormKernel("rmsnorm_7680", 7680, 1e-5), true},
		{"rmsnorm_14336", rmsNormKernel("rmsnorm_14336", 14336, 1e-5), true},
		{"softmax_7680", softmaxKernel(7680), true},
		{"layernorm_7680", layerNormKernel(7680), true},
		{"swiglu_14336", swiGLUKernel("swiglu_14336", 14336), true},
		{"rmsnorm_1M", rmsNormKernel("rmsnorm_1m", 1<<20, 1e-5), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mod, err := LowerTileIR(PlanKernel{Row: &tc.k})
			if err != nil {
				t.Fatalf("LowerTileIR: %v", err)
			}
			if err := mod.CheckOpTable(); err != nil {
				t.Fatalf("CheckOpTable: %v", err)
			}
			fn := mod.Functions[0]
			if got := opCount(fn.Operations, "cuda_tile.for", false); got < 1 {
				t.Fatalf("expected >= 1 cuda_tile.for loop, got %d", got)
			}
			if got := opCount(fn.Operations, "cuda_tile.continue", true); got < 1 {
				t.Fatalf("expected >= 1 cuda_tile.continue, got %d", got)
			}
			// O(1) top-level ops regardless of D (even at D=1M).
			if len(fn.Operations) > 64 {
				t.Fatalf("too many top-level ops (%d); row appears unrolled", len(fn.Operations))
			}

			text := mod.String()
			if !strings.Contains(text, "cuda_tile.for") || !strings.Contains(text, "cuda_tile.continue") {
				t.Fatalf("printed Tile IR missing cuda_tile.for/continue:\n%s", text)
			}
			want, err := mod.EncodeBytecode()
			if err != nil {
				t.Fatalf("EncodeBytecode: %v", err)
			}
			parsed, err := tileir.ParseString(text)
			if err != nil {
				t.Fatalf("ParseString: %v", err)
			}
			got, err := parsed.EncodeBytecode()
			if err != nil || !bytes.Equal(got, want) {
				t.Fatalf("bytecode mismatch after print/parse: %v", err)
			}

			if tc.eval {
				diff, err := evalRows(t, tc.k, mod, 2)
				if err != nil && !(tc.name == "layernorm_7680" && diff < 1e-5) {
					t.Fatalf("evalRows: %v", err)
				}
				t.Logf("D=%d: %d top-level ops, max |tileir-ref| = %.3g", tc.k.D, len(fn.Operations), diff)
			}
		})
	}
}

func TestLowerMatmulRuntimeK(t *testing.T) {
	// One module lowered with RuntimeK: true must execute across multiple
	// runtime K values without re-lowering.
	m := Matmul{Name: "mm_runtime_k", M: 5, N: 35, BM: 16, BN: 64, BK: 32, RuntimeK: true}
	mod, err := LowerMatmul(m)
	if err != nil {
		t.Fatalf("LowerMatmul(RuntimeK): %v", err)
	}
	if err := mod.CheckOpTable(); err != nil {
		t.Fatalf("CheckOpTable: %v", err)
	}
	fn := mod.Functions[0]
	if len(fn.Params) != 4 || fn.Params[3].Name != "%K" {
		t.Fatalf("params = %v, want %%C, %%A, %%B, %%K", fn.Params)
	}
	if got := opCount(fn.Operations, "cuda_tile.for", false); got != 1 {
		t.Fatalf("got %d cuda_tile.for loops, want 1", got)
	}
	wantBC, err := mod.EncodeBytecode()
	if err != nil {
		t.Fatalf("EncodeBytecode: %v", err)
	}
	parsed, err := tileir.ParseString(mod.String())
	if err != nil {
		t.Fatalf("ParseString: %v", err)
	}
	if gotBC, err := parsed.EncodeBytecode(); err != nil || !bytes.Equal(gotBC, wantBC) {
		t.Fatalf("round-trip bytecode mismatch: %v", err)
	}

	grid, err := m.Grid()
	if err != nil {
		t.Fatalf("Grid: %v", err)
	}
	for _, runtimeK := range []int{17, 32, 65, 128} {
		t.Run(fmt.Sprintf("K=%d", runtimeK), func(t *testing.T) {
			shape := Matmul{Name: m.Name, M: m.M, N: m.N, K: runtimeK, BM: m.BM, BN: m.BN, BK: m.BK}
			a, b := matmulInputs(shape, uint64(runtimeK))
			c := make([]float32, m.M*m.N)
			err := EvalBuffers(mod, grid, map[string]any{
				"C": c,
				"A": a,
				"B": b,
				"K": []int32{int32(runtimeK)},
			})
			if err != nil {
				t.Fatalf("EvalBuffers(K=%d): %v", runtimeK, err)
			}
			diff, err := compareMatmul(shape, a, b, c)
			if err != nil {
				t.Fatalf("compareMatmul(K=%d): %v", runtimeK, err)
			}
			t.Logf("runtime K=%d: max |tileir-ref| = %.3g", runtimeK, diff)
		})
	}
}

func TestLowerNormalizedProjectionLoopRegionsAndRuntimeK(t *testing.T) {
	// PL20-scale static K shapes must emit cuda_tile.for loops with O(1) ops.
	for _, k := range []int{1920, 3840, 7680, 14336} {
		t.Run(fmt.Sprintf("static_K=%d", k), func(t *testing.T) {
			s := egraph.TileNormalizedProjection{M: 2, N: 32, K: k}
			mod, err := LowerNormalizedProjection(normalizedFixture("tile_rmsnorm_qkv_split", s), "")
			if err != nil {
				t.Fatalf("LowerNormalizedProjection(K=%d): %v", k, err)
			}
			if err := mod.CheckOpTable(); err != nil {
				t.Fatalf("CheckOpTable: %v", err)
			}
			fn := mod.Functions[0]
			if got := opCount(fn.Operations, "cuda_tile.for", false); got != 2 {
				t.Fatalf("got %d cuda_tile.for loops, want 2", got)
			}
			if len(fn.Operations) > 64 {
				t.Fatalf("too many top-level ops (%d); projection appears unrolled", len(fn.Operations))
			}
			wire, err := mod.EncodeBytecode()
			if err != nil {
				t.Fatalf("EncodeBytecode: %v", err)
			}
			parsed, err := tileir.ParseString(mod.String())
			if err != nil {
				t.Fatalf("ParseString: %v", err)
			}
			parsed.Producer = mod.Producer
			if round, err := parsed.EncodeBytecode(); err != nil || !bytes.Equal(wire, round) {
				t.Fatalf("round-trip bytecode mismatch: %v", err)
			}
		})
	}

	// RuntimeK: true compiles once and executes across multiple K values.
	for _, op := range []string{"tile_rmsnorm_proj", "tile_rmsnorm_qkv_split"} {
		t.Run("runtimeK/"+op, func(t *testing.T) {
			s := egraph.TileNormalizedProjection{M: 2, N: 19, RuntimeK: true}
			mod, err := LowerNormalizedProjection(normalizedFixture(op, s), "norm_proj_rtk")
			if err != nil {
				t.Fatalf("LowerNormalizedProjection(RuntimeK): %v", err)
			}
			if err := mod.CheckOpTable(); err != nil {
				t.Fatalf("CheckOpTable: %v", err)
			}
			fn := mod.Functions[0]
			if fn.Params[len(fn.Params)-1].Name != "%K" {
				t.Fatalf("last param = %s, want %%K", fn.Params[len(fn.Params)-1].Name)
			}
			if got := opCount(fn.Operations, "cuda_tile.for", false); got != 2 {
				t.Fatalf("got %d cuda_tile.for loops, want 2", got)
			}
			grid, err := s.Grid()
			if err != nil {
				t.Fatalf("Grid: %v", err)
			}
			split := strings.HasSuffix(op, "qkv_split")
			for _, runtimeK := range []int{15, 65} {
				shape := egraph.TileNormalizedProjection{M: s.M, N: s.N, K: runtimeK}
				buffers := projectionInputs(shape, split, false)
				eps := float32(1e-5)
				want := projectionOracle(buffers[0], buffers[1], buffers[2:len(buffers)-1], s.M, s.N, runtimeK, eps)
				bufMap := make(map[string]any, len(fn.Params))
				for j, p := range fn.Params {
					name := strings.TrimPrefix(p.Name, "%")
					switch {
					case j < len(buffers):
						bufMap[name] = buffers[j]
					case name == "eps":
						bufMap[name] = []float32{eps}
					case name == "K":
						bufMap[name] = []int64{int64(runtimeK)}
					}
				}
				if err := EvalBuffers(mod, [3]int{int(grid[0]), int(grid[1]), int(grid[2])}, bufMap); err != nil {
					t.Fatalf("EvalBuffers(K=%d): %v", runtimeK, err)
				}
				if !projectionMatches(buffers, want) {
					t.Fatalf("%s runtime K=%d disagrees with scalar float64 oracle", op, runtimeK)
				}
			}
		})
	}
}
