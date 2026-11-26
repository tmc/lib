package lower

import (
	"errors"
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func TestLowerTileIRPlanProjection(t *testing.T) {
	const n, depth = 128, 128
	for _, tc := range []struct {
		name string
		k    PlanKernel
		out  DType
	}{
		{"skinny", PlanKernel{M: 3, GEMM: &SkinnyGEMM{Name: "proj", N: n, K: depth, MaxM: 4, Weight: WeightBF16, Out: F32}}, F32},
		{"tile", PlanKernel{M: 17, Tile: &TileGEMM{Name: "proj", N: n, K: depth, Weight: WeightBF16, Out: BF16}}, BF16},
		{"mma", PlanKernel{M: 7, MMA: &SkinnyMMA{Name: "proj", N: n, K: depth, MaxM: 8, SplitK: 1, Out: F32}}, F32},
		{"umma", PlanKernel{M: 9, UMMA: &UMMAGEMM{Name: "proj", N: n, K: depth, MaxM: 16, Weight: WeightBF16, Out: BF16}}, BF16},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := tc.k.M
			mods, err := LowerPlan(&Plan{Kernels: []PlanKernel{tc.k}})
			if err != nil {
				t.Fatal(err)
			}
			mod, err := tileir.ParseString(mods[0].String())
			if err != nil {
				t.Fatal(err)
			}
			params := mod.Functions[0].Params
			if len(params) != 3 || params[0].Name != "%A" || params[1].Name != "%B" || params[2].Name != "%C" {
				t.Fatalf("parameters must follow PlanKernel.Args x, w, out: %v", params)
			}
			grid, err := tc.k.TileIRGrid()
			if err != nil {
				t.Fatal(err)
			}
			a, b := make([]uint16, m*depth), make([]uint16, n*depth)
			for i := range a {
				a[i] = cuda.BF16bits(float32((7*i)%17-8) / 8)
			}
			for i := range b {
				b[i] = cuda.BF16bits(float32((11*i)%23-11) / 16)
			}
			f32, bf16 := make([]float32, m*n+1), make([]uint16, m*n+1)
			f32[m*n], bf16[m*n] = 43, 0xdead
			bufs := map[string]any{"A": a, "B": b, "C": f32}
			if tc.out == BF16 {
				bufs["C"] = bf16
			}
			if err := EvalBuffers(mod, grid, bufs); err != nil {
				t.Fatal(err)
			}
			decode := func(x uint16) float32 { return math.Float32frombits(uint32(x) << 16) }
			for i := range m {
				for j := range n {
					var want float32
					for k := range depth {
						want += decode(a[i*depth+k]) * decode(b[j*depth+k])
					}
					idx := i*n + j
					if tc.out == BF16 {
						if bf16[idx] != cuda.BF16bits(want) {
							t.Fatalf("output[%d,%d] = %g, want BF16 %g", i, j, decode(bf16[idx]), want)
						}
					} else if f32[idx] != want {
						t.Fatalf("output[%d,%d] = %g, want %g", i, j, f32[idx], want)
					}
				}
			}
			if f32[m*n] != 43 || bf16[m*n] != 0xdead {
				t.Fatal("store beyond the output matrix")
			}
		})
	}
}

func TestLowerTileIRProjectionRefusals(t *testing.T) {
	g := SkinnyGEMM{Name: "proj", N: 64, K: 64, MaxM: 4, Weight: WeightBF16, Out: F32}
	for _, tc := range []struct {
		field  string
		mutate func(*SkinnyGEMM)
	}{
		{"SkinnyGEMM.X", func(g *SkinnyGEMM) { g.X = F32 }},
		{"SkinnyGEMM.Epilogue", func(g *SkinnyGEMM) { g.Epilogue = MustLambda("(silu $0)") }},
		{"SkinnyGEMM.SplitK", func(g *SkinnyGEMM) { g.SplitK = 2 }},
		{"SkinnyGEMM.FaultSkip", func(g *SkinnyGEMM) { g.FaultSkip = true }},
	} {
		t.Run(tc.field, func(t *testing.T) {
			changed := g
			tc.mutate(&changed)
			_, err := LowerTileIR(PlanKernel{M: 1, GEMM: &changed})
			var unsupported *UnsupportedError
			if !errors.As(err, &unsupported) || unsupported.Field != tc.field {
				t.Fatalf("got %v, want unsupported field %s", err, tc.field)
			}
		})
	}
}
