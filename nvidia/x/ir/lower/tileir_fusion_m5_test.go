package lower

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

const m5GPUGateEnv = "CUDATEST_RUN_M5_GATE"

func m5VerifyTileIRRoundTrip(t *testing.T, mod *tileir.Module) {
	t.Helper()
	ver := evalVersion(mod)
	wantBC, err := mod.EncodeBytecodeVersion(ver)
	if err != nil {
		t.Fatalf("EncodeBytecodeVersion(%v): %v", ver, err)
	}
	parsed, err := tileir.ParseString(mod.String())
	if err != nil {
		t.Fatalf("ParseString: %v", err)
	}
	gotBC, err := parsed.EncodeBytecodeVersion(ver)
	if err != nil || !bytes.Equal(gotBC, wantBC) {
		t.Fatalf("bytecode round-trip mismatch: %v", err)
	}
}

func m5RandBF16(n int, scale float32, seed uint64) []uint16 {
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	out := make([]uint16, n)
	for i := range out {
		out[i] = cuda.BF16bits((rng.Float32()*2 - 1) * scale)
	}
	return out
}

func TestM5FusedAddRMSNormProjParity(t *testing.T) {
	shapes := []struct {
		name       string
		m, n, k    int
		transposeW bool
		sumPrec    egraph.RMSNormSumPrecision
	}{
		// Representative PL20 decode M in {1, 8, 32} with QKV / linear shapes.
		{name: "m1_qkv_bf16sum", m: 1, n: 192, k: 128, transposeW: true, sumPrec: egraph.SumPrecisionBF16},
		{name: "m8_qkv_bf16sum", m: 8, n: 192, k: 128, transposeW: false, sumPrec: egraph.SumPrecisionBF16},
		{name: "m32_qkv_fp32sum", m: 32, n: 128, k: 128, transposeW: true, sumPrec: egraph.SumPrecisionFP32},
		{name: "pl20_m1_k960_n960", m: 1, n: 960, k: 960, transposeW: true, sumPrec: egraph.SumPrecisionBF16},
		{name: "pl20_m8_k960_n1920", m: 8, n: 1920, k: 960, transposeW: true, sumPrec: egraph.SumPrecisionBF16},
	}

	for idx, tc := range shapes {
		t.Run(tc.name, func(t *testing.T) {
			spec := FusedAddRMSNormProj{
				Name:         "m5_add_rmsnorm_" + tc.name,
				M:            tc.m,
				N:            tc.n,
				K:            tc.k,
				Eps:          1e-6,
				InputDType:   BF16,
				OutputDType:  BF16,
				TransposeW:   tc.transposeW,
				SumPrecision: tc.sumPrec,
			}
			mod, err := LowerFusedAddRMSNormProj(spec)
			if err != nil {
				t.Fatalf("LowerFusedAddRMSNormProj: %v", err)
			}
			m5VerifyTileIRRoundTrip(t, mod)

			grid, err := spec.Grid()
			if err != nil {
				t.Fatalf("Grid: %v", err)
			}
			blocks, full := selectEvalBlocks(grid, tc.m, tc.n, tc.k)
			// Always include block (0,0,0) so by==0 writes ResOut.
			if !full && (len(blocks) == 0 || blocks[0] != [3]int{0, 0, 0}) {
				blocks = append([][3]int{{0, 0, 0}}, blocks...)
			}

			seed := uint64(101 + idx*37)
			xBits := m5RandBF16(tc.m*tc.k, 0.5, seed)
			resBits := m5RandBF16(tc.m*tc.k, 0.5, seed+1)
			normWBits := m5RandBF16(tc.k, 1.0, seed+2)
			projWBits := m5RandBF16(tc.n*tc.k, 0.25, seed+3)

			const guard = 32
			const bf16Guard uint16 = 0xdead
			outBits := make([]uint16, tc.m*tc.n+guard)
			resOutBits := make([]uint16, tc.m*tc.k+guard)
			for i := tc.m * tc.n; i < len(outBits); i++ {
				outBits[i] = bf16Guard
			}
			for i := tc.m * tc.k; i < len(resOutBits); i++ {
				resOutBits[i] = bf16Guard
			}

			bufs := map[string]any{
				"Out":    outBits,
				"ResOut": resOutBits,
				"X":      xBits,
				"Res":    resBits,
				"NormW":  normWBits,
				"ProjW":  projWBits,
			}
			if err := evalBlocks(mod, grid, blocks, bufs); err != nil {
				t.Fatalf("evalBlocks: %v", err)
			}
			for i, v := range outBits[tc.m*tc.n:] {
				if v != bf16Guard {
					t.Fatalf("Out OOB write at guard[%d]: got 0x%04x, want 0x%04x", i, v, bf16Guard)
				}
			}
			for i, v := range resOutBits[tc.m*tc.k:] {
				if v != bf16Guard {
					t.Fatalf("ResOut OOB write at guard[%d]: got 0x%04x, want 0x%04x", i, v, bf16Guard)
				}
			}

			refOut, refResOut := RefAddRMSNormProjBF16(
				xBits, resBits, normWBits, projWBits,
				tc.m, tc.n, tc.k, spec.Eps, tc.sumPrec, tc.transposeW,
			)

			normSpec, err := spec.norm()
			if err != nil {
				t.Fatalf("norm: %v", err)
			}
			// Verify ResOut for rows covered by bx=0.
			resRows := min(tc.m, normSpec.BM)
			for r := range resRows {
				for l := range tc.k {
					got := resOutBits[r*tc.k+l]
					want := refResOut[r*tc.k+l]
					if got != want {
						t.Fatalf("ResOut[%d,%d] = 0x%04x, want 0x%04x", r, l, got, want)
					}
				}
			}

			// Verify Out for evaluated tiles.
			checkTile := func(bx, by int) {
				r0, c0 := bx*normSpec.BM, by*normSpec.BN
				r1 := min(r0+normSpec.BM, tc.m)
				c1 := min(c0+normSpec.BN, tc.n)
				for r := r0; r < r1; r++ {
					for c := c0; c < c1; c++ {
						got := float64(cuda.BF16frombits(outBits[r*tc.n+c]))
						want := float64(cuda.BF16frombits(cuda.BF16bits(float32(refOut[r*tc.n+c]))))
						tol := 0.03 + 0.03*math.Abs(want)
						if math.IsNaN(got) || math.Abs(got-want) > tol {
							t.Fatalf("Out[%d,%d] = %v, want %v (ref=%v, tol=%.3g)", r, c, got, want, refOut[r*tc.n+c], tol)
						}
					}
				}
			}
			if full {
				for bx := range grid[0] {
					for by := range grid[1] {
						checkTile(bx, by)
					}
				}
			} else {
				for _, blk := range blocks {
					checkTile(blk[0], blk[1])
				}
			}
		})
	}
}

// TestM5AddRMSNormSumPrecisionBF16vsFP32 proves that sum_precision=bf16 (stock
// PL20 default) and sum_precision=fp32 produce distinct results on inputs with
// sub-BF16 residual deltas, and each matches its respective CPU reference.
func TestM5AddRMSNormSumPrecisionBF16vsFP32(t *testing.T) {
	const m, n, k = 1, 64, 64
	xBits := make([]uint16, m*k)
	resBits := make([]uint16, m*k)
	normWBits := make([]uint16, k)
	projWBits := make([]uint16, k*n)

	// 1.0 + 0.00390625 (= 2^-8): in BF16 (7-bit mantissa, ULP at 1.0 is 2^-7 = 0.0078125),
	// 1.0 + 2^-8 rounds back to 1.0 (tie-to-even), whereas in FP32 it stays 1.00390625!
	for i := range xBits {
		if i%2 == 0 {
			xBits[i] = cuda.BF16bits(1.0)
			resBits[i] = cuda.BF16bits(0.00390625) // 2^-8
		} else {
			xBits[i] = cuda.BF16bits(-1.0)
			resBits[i] = cuda.BF16bits(-0.00390625)
		}
	}
	for i := range normWBits {
		normWBits[i] = cuda.BF16bits(1.0)
	}
	for l := range k {
		for c := range n {
			if l%2 == 0 {
				projWBits[l*n+c] = cuda.BF16bits(1.0)
			} else {
				projWBits[l*n+c] = cuda.BF16bits(0.5)
			}
		}
	}

	runMode := func(prec egraph.RMSNormSumPrecision) ([]float32, []float64) {
		spec := FusedAddRMSNormProj{
			Name:         "m5_prec_" + string(prec),
			M:            m,
			N:            n,
			K:            k,
			Eps:          1e-6,
			InputDType:   BF16,
			OutputDType:  F32,
			SumPrecision: prec,
		}
		mod, err := LowerFusedAddRMSNormProj(spec)
		if err != nil {
			t.Fatalf("LowerFusedAddRMSNormProj(%s): %v", prec, err)
		}
		grid, err := spec.Grid()
		if err != nil {
			t.Fatalf("Grid: %v", err)
		}
		out := make([]float32, m*n)
		resOut := make([]uint16, m*k)
		bufs := map[string]any{
			"Out": out, "ResOut": resOut,
			"X": xBits, "Res": resBits, "NormW": normWBits, "ProjW": projWBits,
		}
		if err := evalBuffers(mod, grid, bufs, nil); err != nil {
			t.Fatalf("evalBuffers(%s): %v", prec, err)
		}
		ref, _ := RefAddRMSNormProjBF16(xBits, resBits, normWBits, projWBits, m, n, k, spec.Eps, prec, false)
		return out, ref
	}

	outBF16, refBF16 := runMode(egraph.SumPrecisionBF16)
	outFP32, refFP32 := runMode(egraph.SumPrecisionFP32)

	for i := range outBF16 {
		if math.Abs(float64(outBF16[i])-refBF16[i]) > 0.05 {
			t.Fatalf("bf16 mode out[%d] = %v, ref = %v", i, outBF16[i], refBF16[i])
		}
		if math.Abs(float64(outFP32[i])-refFP32[i]) > 0.05 {
			t.Fatalf("fp32 mode out[%d] = %v, ref = %v", i, outFP32[i], refFP32[i])
		}
	}
	// Verify the two modes are genuinely distinct on asymmetric residual rounding.
	// Use a second asymmetric pattern where even indices stay 1.0+2^-8 and odd are 0.
	for i := range xBits {
		if i%2 == 0 {
			xBits[i] = cuda.BF16bits(1.0)
			resBits[i] = cuda.BF16bits(0.00390625)
		} else {
			xBits[i] = cuda.BF16bits(0.0)
			resBits[i] = cuda.BF16bits(0.00390625)
		}
	}
	outBF16b, refBF16b := runMode(egraph.SumPrecisionBF16)
	outFP32b, refFP32b := runMode(egraph.SumPrecisionFP32)
	if math.Abs(float64(outBF16b[0])-refBF16b[0]) > 0.05 {
		t.Fatalf("bf16 asymmetric out[0] = %v, ref = %v", outBF16b[0], refBF16b[0])
	}
	if math.Abs(float64(outFP32b[0])-refFP32b[0]) > 0.05 {
		t.Fatalf("fp32 asymmetric out[0] = %v, ref = %v", outFP32b[0], refFP32b[0])
	}
	if outBF16b[0] == outFP32b[0] {
		t.Fatalf("expected bf16 vs fp32 sum_precision to differ on asymmetric input, both got %v", outBF16b[0])
	}
}

func TestM5FusedGateUpSwiGLUParity(t *testing.T) {
	bf16Spec := egraph.ScaleSpecBF16()
	mxfp8Spec := egraph.ScaleSpecMXFP8(egraph.ScaleStorageFlat, egraph.ScaleVec1X)

	t.Run("bf16_shapes", func(t *testing.T) {
		for idx, tc := range []struct {
			name       string
			m, n, k    int
			transposeW bool
			paired     bool
		}{
			{name: "m1_separate", m: 1, n: 128, k: 128, transposeW: false, paired: false},
			{name: "m8_paired_w1", m: 8, n: 128, k: 128, transposeW: true, paired: true},
			{name: "m32_paired_w1", m: 32, n: 192, k: 128, transposeW: true, paired: true},
			{name: "pl20_m1_k960_n1920", m: 1, n: 1920, k: 960, transposeW: true, paired: true},
		} {
			t.Run(tc.name, func(t *testing.T) {
				spec := FusedGateUpSwiGLU{
					Name:         "m5_swiglu_" + tc.name,
					M:            tc.m,
					N:            tc.n,
					K:            tc.k,
					Scale:        &bf16Spec,
					OutputDType:  BF16,
					TransposeW:   tc.transposeW,
					PairedWeight: tc.paired,
				}
				mod, err := LowerFusedGateUpSwiGLU(spec)
				if err != nil {
					t.Fatalf("LowerFusedGateUpSwiGLU: %v", err)
				}
				m5VerifyTileIRRoundTrip(t, mod)

				grid, err := spec.Grid()
				if err != nil {
					t.Fatalf("Grid: %v", err)
				}
				blocks, full := selectEvalBlocks(grid, tc.m, tc.n, tc.k)

				seed := uint64(303 + idx*41)
				xBits := m5RandBF16(tc.m*tc.k, 0.5, seed)
				wgBits := m5RandBF16(tc.n*tc.k, 0.25, seed+1)
				wuBits := m5RandBF16(tc.n*tc.k, 0.25, seed+2)

				const guard = 32
				const bf16Guard uint16 = 0xdead
				outBits := make([]uint16, tc.m*tc.n+guard)
				for i := tc.m * tc.n; i < len(outBits); i++ {
					outBits[i] = bf16Guard
				}
				bufs := map[string]any{"Out": outBits, "X": xBits}
				if tc.paired {
					w1 := append(append([]uint16(nil), wgBits...), wuBits...)
					bufs["W1"] = w1
				} else {
					bufs["WGate"] = wgBits
					bufs["WUp"] = wuBits
				}
				if err := evalBlocks(mod, grid, blocks, bufs); err != nil {
					t.Fatalf("evalBlocks: %v", err)
				}
				for i, v := range outBits[tc.m*tc.n:] {
					if v != bf16Guard {
						t.Fatalf("OOB write at guard[%d]: 0x%04x", i, v)
					}
				}

				normSpec, err := spec.norm()
				if err != nil {
					t.Fatalf("norm: %v", err)
				}
				ref := RefGateUpSwiGLUBF16(xBits, wgBits, wuBits, tc.m, tc.n, tc.k, tc.transposeW)
				checkTile := func(bx, by int) {
					r0, c0 := bx*normSpec.BM, by*normSpec.BN
					r1 := min(r0+normSpec.BM, tc.m)
					c1 := min(c0+normSpec.BN, tc.n)
					for r := r0; r < r1; r++ {
						for c := c0; c < c1; c++ {
							got := float64(cuda.BF16frombits(outBits[r*tc.n+c]))
							want := float64(cuda.BF16frombits(cuda.BF16bits(float32(ref[r*tc.n+c]))))
							tol := 0.03 + 0.03*math.Abs(want)
							if math.IsNaN(got) || math.Abs(got-want) > tol {
								t.Fatalf("SwiGLU[%d,%d] = %v, want %v (ref=%v, tol=%.3g)", r, c, got, want, ref[r*tc.n+c], tol)
							}
						}
					}
				}
				if full {
					for bx := range grid[0] {
						for by := range grid[1] {
							checkTile(bx, by)
						}
					}
				} else {
					for _, blk := range blocks {
						checkTile(blk[0], blk[1])
					}
				}
			})
		}
	})

	t.Run("mxfp8_m8_n64_k128", func(t *testing.T) {
		const m, n, k = 8, 64, 128
		spec := FusedGateUpSwiGLU{
			Name:        "m5_swiglu_mxfp8",
			M:           m,
			N:           n,
			K:           k,
			Scale:       &mxfp8Spec,
			OutputDType: F32,
		}
		mod, err := LowerFusedGateUpSwiGLU(spec)
		if err != nil {
			t.Fatalf("LowerFusedGateUpSwiGLU(mxfp8): %v", err)
		}
		m5VerifyTileIRRoundTrip(t, mod)
		grid, err := spec.Grid()
		if err != nil {
			t.Fatalf("Grid: %v", err)
		}
		x, wg, sx, swg := pl20MXFP8Data(m, n, k, 701)
		_, wu, _, swu := pl20MXFP8Data(m, n, k, 709)
		out := make([]float32, m*n)
		bufs := map[string]any{
			"Out": out, "X": x, "WGate": wg, "WUp": wu,
			"SX": sx, "SWGate": swg, "SWUp": swu,
		}
		if err := evalBuffers(mod, grid, bufs, nil); err != nil {
			t.Fatalf("evalBuffers(mxfp8): %v", err)
		}
		for r := range m {
			for c := range n {
				gRef := mxfp8DotRef(x, wg, sx, swg, m, n, k, r, c)
				uRef := mxfp8DotRef(x, wu, sx, swu, m, n, k, r, c)
				want := (gRef / (1.0 + math.Exp(-gRef))) * uRef
				got := float64(out[r*n+c])
				tol := 1e-2 + 1e-3*math.Abs(want)
				if math.IsNaN(got) || math.Abs(got-want) > tol {
					t.Fatalf("MXFP8 SwiGLU[%d,%d] = %v, want %v (tol=%.3g)", r, c, got, want, tol)
				}
			}
		}
	})
}

func TestM5GroupedMatmulParity(t *testing.T) {
	bf16Spec := egraph.ScaleSpecBF16()
	mxfp8Spec := egraph.ScaleSpecMXFP8(egraph.ScaleStorageFlat, egraph.ScaleVec1X)

	// Representative MoE decode routing distributions for M in {1, 8, 32} total tokens,
	// including an empty expert (0 tokens) and non-contiguous expert IDs.
	routings := []struct {
		name       string
		numExperts int
		offsets    []int32
		ids        []int32
	}{
		{
			name:       "m1_single_expert",
			numExperts: 4,
			offsets:    []int32{0, 1},
			ids:        []int32{2},
		},
		{
			name:       "m8_three_experts_with_empty",
			numExperts: 6,
			offsets:    []int32{0, 3, 3, 8},
			ids:        []int32{4, 1, 0},
		},
		{
			name:       "m32_four_experts",
			numExperts: 8,
			offsets:    []int32{0, 5, 14, 19, 32},
			ids:        []int32{7, 2, 5, 1},
		},
	}

	t.Run("bf16", func(t *testing.T) {
		for idx, rt := range routings {
			for _, transposeW := range []bool{false, true} {
				name := fmt.Sprintf("%s_trans%t", rt.name, transposeW)
				t.Run(name, func(t *testing.T) {
					const n, k = 128, 128
					totalTokens := int(rt.offsets[len(rt.offsets)-1])
					g := GroupedMatmul{
						Name:          "m5_gmm_bf16_" + name,
						ActiveExperts: len(rt.ids),
						N:             n,
						K:             k,
						Scale:         &bf16Spec,
						OutputDType:   BF16,
						TransposeW:    transposeW,
					}
					mod, err := LowerGroupedMatmul(g)
					if err != nil {
						t.Fatalf("LowerGroupedMatmul: %v", err)
					}
					m5VerifyTileIRRoundTrip(t, mod)
					grid, err := g.Grid()
					if err != nil {
						t.Fatalf("Grid: %v", err)
					}

					seed := uint64(900 + idx*19)
					xBits := m5RandBF16(totalTokens*k, 0.5, seed)
					wBits := m5RandBF16(rt.numExperts*n*k, 0.25, seed+1)

					const guard = 32
					const bf16Guard uint16 = 0xdead
					outBits := make([]uint16, totalTokens*n+guard)
					for i := totalTokens * n; i < len(outBits); i++ {
						outBits[i] = bf16Guard
					}
					bufs := map[string]any{
						"Out":           outBits,
						"X":             xBits,
						"W":             wBits,
						"ExpertOffsets": rt.offsets,
						"ExpertIDs":     rt.ids,
					}
					if err := evalBuffers(mod, grid, bufs, nil); err != nil {
						t.Fatalf("evalBuffers: %v", err)
					}
					for i, v := range outBits[totalTokens*n:] {
						if v != bf16Guard {
							t.Fatalf("OOB write at guard[%d]: 0x%04x", i, v)
						}
					}

					ref := RefGroupedMatmulBF16(xBits, wBits, rt.offsets, rt.ids, totalTokens, n, k, transposeW)
					for r := range totalTokens {
						for c := range n {
							got := float64(cuda.BF16frombits(outBits[r*n+c]))
							want := float64(cuda.BF16frombits(cuda.BF16bits(float32(ref[r*n+c]))))
							tol := 0.03 + 0.03*math.Abs(want)
							if math.IsNaN(got) || math.Abs(got-want) > tol {
								t.Fatalf("BF16 GroupedMatmul[%d,%d] = %v, want %v (ref=%v, tol=%.3g)", r, c, got, want, ref[r*n+c], tol)
							}
						}
					}
				})
			}
		}
	})

	t.Run("mxfp8", func(t *testing.T) {
		for idx, rt := range routings {
			for _, transposeW := range []bool{false, true} {
				name := fmt.Sprintf("%s_trans%t", rt.name, transposeW)
				t.Run(name, func(t *testing.T) {
					const n, k = 64, 128
					const blk = 32
					totalTokens := int(rt.offsets[len(rt.offsets)-1])
					g := GroupedMatmul{
						Name:          "m5_gmm_mxfp8_" + name,
						ActiveExperts: len(rt.ids),
						N:             n,
						K:             k,
						Scale:         &mxfp8Spec,
						OutputDType:   F32,
						TransposeW:    transposeW,
					}
					mod, err := LowerGroupedMatmul(g)
					if err != nil {
						t.Fatalf("LowerGroupedMatmul(mxfp8): %v", err)
					}
					m5VerifyTileIRRoundTrip(t, mod)
					grid, err := g.Grid()
					if err != nil {
						t.Fatalf("Grid: %v", err)
					}

					ks := k / blk
					ksStride := AlignScaleStride(ks)
					nStride := AlignScaleStride(n)
					rng := rand.New(rand.NewPCG(uint64(1200+idx*23), 0xabcdef))
					scales := [5]float32{0.25, 0.5, 1.0, 2.0, 4.0}

					x := make([]uint8, totalTokens*k)
					for i := range x {
						x[i] = cuda.E4M3bits((rng.Float32()*2 - 1) * 0.5)
					}
					sx := make([]uint8, totalTokens*ksStride)
					for r := range totalTokens {
						for kb := range ks {
							sx[r*ksStride+kb] = QuantizeUE8M0(scales[rng.IntN(len(scales))])
						}
					}

					w := make([]uint8, rt.numExperts*n*k)
					for i := range w {
						w[i] = cuda.E4M3bits((rng.Float32()*2 - 1) * 0.5)
					}
					var sw []uint8
					if transposeW {
						sw = make([]uint8, rt.numExperts*n*ksStride)
						for e := range rt.numExperts {
							for c := range n {
								for kb := range ks {
									sw[e*n*ksStride+c*ksStride+kb] = QuantizeUE8M0(scales[rng.IntN(len(scales))])
								}
							}
						}
					} else {
						sw = make([]uint8, rt.numExperts*ks*nStride)
						for e := range rt.numExperts {
							for kb := range ks {
								for c := range n {
									sw[e*ks*nStride+kb*nStride+c] = QuantizeUE8M0(scales[rng.IntN(len(scales))])
								}
							}
						}
					}

					const guard = 32
					out := make([]float32, totalTokens*n+guard)
					for i := totalTokens * n; i < len(out); i++ {
						out[i] = float32(math.NaN())
					}
					bufs := map[string]any{
						"Out":           out,
						"X":             x,
						"W":             w,
						"SX":            sx,
						"SW":            sw,
						"ExpertOffsets": rt.offsets,
						"ExpertIDs":     rt.ids,
					}
					if err := evalBuffers(mod, grid, bufs, nil); err != nil {
						t.Fatalf("evalBuffers(mxfp8): %v", err)
					}
					for i, v := range out[totalTokens*n:] {
						if !math.IsNaN(float64(v)) {
							t.Fatalf("MXFP8 OOB write at guard[%d]: %v", i, v)
						}
					}

					ref := RefGroupedMatmulMXFP8(x, w, sx, sw, rt.offsets, rt.ids, totalTokens, n, k, transposeW)
					for r := range totalTokens {
						for c := range n {
							got := float64(out[r*n+c])
							want := ref[r*n+c]
							tol := 1e-3 + 1e-4*math.Abs(want)
							if math.IsNaN(got) || math.Abs(got-want) > tol {
								t.Fatalf("MXFP8 GroupedMatmul[%d,%d] = %v, want %v (tol=%.3g)", r, c, got, want, tol)
							}
						}
					}
				})
			}
		}
	})
}

type m5SASSStats struct {
	UTMALDG int
	UTCMMA  int
	STL     int
	LDL     int
	Spills  int
	Narrow  int
	Total   int
}

func countM5SASS(dis *sass.Disassembly) m5SASSStats {
	var c m5SASSStats
	if dis == nil {
		return c
	}
	for _, fn := range dis.Functions {
		for _, inst := range fn.Instructions {
			op := strings.ToUpper(strings.TrimSpace(inst.Opcode))
			if op == "" {
				continue
			}
			c.Total++
			parts := strings.Split(op, ".")
			base := parts[0]
			switch {
			case base == "UTMALDG":
				c.UTMALDG++
			case strings.HasPrefix(base, "UTC") && strings.Contains(base, "MMA"):
				c.UTCMMA++
			case base == "STL":
				c.STL++
				c.Spills++
			case base == "LDL":
				c.LDL++
				c.Spills++
			case base == "LDG":
				for _, mod := range parts[1:] {
					if mod == "U8" || mod == "U16" || mod == "S8" || mod == "S16" {
						c.Narrow++
						break
					}
				}
			}
		}
	}
	return c
}

// TestM5TileIRTMAStructureAndAccumulatorBudget verifies on host that all M5
// fused lowerings emit TMA-eligible tensor_view + partition_view +
// load_view_tko IR (with 16B div_by assumptions, allow_tma hints, and
// join_tokens), keep tile accumulator footprints bounded below the sm_103a
// register-spill cliff, and correctly classify STL/LDL/UTMALDG SASS ops.
func TestM5TileIRTMAStructureAndAccumulatorBudget(t *testing.T) {
	bf16Spec := egraph.ScaleSpecBF16()
	mxfp8Spec := egraph.ScaleSpecMXFP8(egraph.ScaleStorageFlat, egraph.ScaleVec1X)

	cases := []struct {
		name      string
		build     func() (*tileir.Module, int, int, int, int, error) // mod, bm, bn, bk, numAcc
		minBM     int
		minBK     int
		maxAccElm int
	}{
		{
			name:      "add_rmsnorm_qkv_bf16_m1_k960_n960",
			minBM:     64,
			minBK:     64,
			maxAccElm: 4096,
			build: func() (*tileir.Module, int, int, int, int, error) {
				s := FusedAddRMSNormProj{
					Name:         "pl20_m5_add_rmsnorm_qkv",
					M:            1,
					N:            960,
					K:            960,
					InputDType:   BF16,
					OutputDType:  BF16,
					TransposeW:   true,
					SumPrecision: egraph.SumPrecisionBF16,
				}
				ns, err := s.norm()
				if err != nil {
					return nil, 0, 0, 0, 0, err
				}
				mod, err := LowerFusedAddRMSNormProj(s)
				return mod, ns.BM, ns.BN, ns.BK, 1, err
			},
		},
		{
			name:      "gate_up_swiglu_bf16_m8_k960_n1920",
			minBM:     64,
			minBK:     64,
			maxAccElm: 4096,
			build: func() (*tileir.Module, int, int, int, int, error) {
				s := FusedGateUpSwiGLU{
					Name:         "pl20_m5_gate_up_swiglu",
					M:            8,
					N:            1920,
					K:            960,
					Scale:        &bf16Spec,
					OutputDType:  BF16,
					TransposeW:   true,
					PairedWeight: true,
				}
				ns, err := s.norm()
				if err != nil {
					return nil, 0, 0, 0, 0, err
				}
				mod, err := LowerFusedGateUpSwiGLU(s)
				return mod, ns.BM, ns.BN, ns.BK, 2, err
			},
		},
		{
			name:      "gate_up_swiglu_mxfp8_m8_k960_n1920",
			minBM:     128,
			minBK:     128,
			maxAccElm: 8192,
			build: func() (*tileir.Module, int, int, int, int, error) {
				s := FusedGateUpSwiGLU{
					Name:         "pl20_m5_gate_up_swiglu_mxfp8",
					M:            8,
					N:            1920,
					K:            960,
					Scale:        &mxfp8Spec,
					OutputDType:  F32,
					TransposeW:   true,
					PairedWeight: true,
				}
				ns, err := s.norm()
				if err != nil {
					return nil, 0, 0, 0, 0, err
				}
				mod, err := LowerFusedGateUpSwiGLU(s)
				return mod, ns.BM, ns.BN, ns.BK, 2, err
			},
		},
		{
			name:      "grouped_matmul_bf16_e4_k960_n960",
			minBM:     64,
			minBK:     64,
			maxAccElm: 4096,
			build: func() (*tileir.Module, int, int, int, int, error) {
				g := GroupedMatmul{
					Name:          "pl20_m5_gmm_bf16",
					ActiveExperts: 4,
					N:             960,
					K:             960,
					Scale:         &bf16Spec,
					OutputDType:   BF16,
					TransposeW:    true,
				}
				ng, err := g.norm()
				if err != nil {
					return nil, 0, 0, 0, 0, err
				}
				mod, err := LowerGroupedMatmul(g)
				return mod, ng.BM, ng.BN, ng.BK, 1, err
			},
		},
		{
			name:      "grouped_matmul_mxfp8_e4_k960_n960",
			minBM:     128,
			minBK:     128,
			maxAccElm: 4096,
			build: func() (*tileir.Module, int, int, int, int, error) {
				g := GroupedMatmul{
					Name:          "pl20_m5_gmm_mxfp8",
					ActiveExperts: 4,
					N:             960,
					K:             960,
					Scale:         &mxfp8Spec,
					OutputDType:   F32,
					TransposeW:    true,
				}
				ng, err := g.norm()
				if err != nil {
					return nil, 0, 0, 0, 0, err
				}
				mod, err := LowerGroupedMatmul(g)
				return mod, ng.BM, ng.BN, ng.BK, 1, err
			},
		},
	}

	requiredOps := []string{
		"make_tensor_view",
		"make_partition_view",
		"load_view_tko",
		"predicate = div_by<16>",
		"allow_tma = true",
		"join_tokens",
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mod, bm, bn, bk, numAcc, err := tc.build()
			if err != nil {
				t.Fatalf("build: %v", err)
			}
			m5VerifyTileIRRoundTrip(t, mod)

			if bm < tc.minBM || bk < tc.minBK {
				t.Fatalf("tile %dx%dx%d below sm_103 floor (minBM=%d, minBK=%d)", bm, bn, bk, tc.minBM, tc.minBK)
			}
			accElems := numAcc * bm * bn
			if accElems > tc.maxAccElm {
				t.Fatalf("accumulator footprint %d*%d*%d = %d > budget %d", numAcc, bm, bn, accElems, tc.maxAccElm)
			}

			ir := mod.String()
			for _, tok := range requiredOps {
				if !strings.Contains(ir, tok) {
					t.Errorf("missing %q in Tile IR for %s", tok, tc.name)
				}
			}
		})
	}

	t.Run("grouped_matmul_staging_and_unroll_guard", func(t *testing.T) {
		for _, tc := range []struct {
			name            string
			spec            *egraph.ScaleSpec
			outDType        DType
			wantTMALoads    int
			wantNoTMALoads  int
			wantTMALatency  string
		}{
			{
				name:           "bf16",
				spec:           &bf16Spec,
				outDType:       BF16,
				wantTMALoads:   2,
				wantNoTMALoads: 0,
				wantTMALatency: "latency = 4",
			},
			{
				name:           "mxfp8",
				spec:           &mxfp8Spec,
				outDType:       F32,
				wantTMALoads:   2,
				wantNoTMALoads: 2,
				wantTMALatency: "latency = 2",
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				mod, err := LowerGroupedMatmul(GroupedMatmul{
					Name:          "pl20_m5_gmm_" + tc.name,
					ActiveExperts: 4,
					N:             960,
					K:             960,
					Scale:         tc.spec,
					OutputDType:   tc.outDType,
					TransposeW:    true,
				})
				if err != nil {
					t.Fatalf("LowerGroupedMatmul(%s): %v", tc.name, err)
				}
				m5VerifyTileIRRoundTrip(t, mod)
				if errs := mod.VerifyShapes(); len(errs) > 0 {
					t.Fatalf("VerifyShapes(%s): %v", tc.name, errs)
				}

				constDefs := make(map[string]bool)
				var forLoops, tmaLoads, noTMALoads int
				var walk func([]*tileir.Operation)
				walk = func(ops []*tileir.Operation) {
					for _, op := range ops {
						if op.OpCode == "cuda_tile.constant" {
							for _, r := range op.Results {
								constDefs[r] = true
							}
						}
						if op.OpCode == "cuda_tile.for" {
							forLoops++
							if len(op.Operands) < 2 {
								t.Fatalf("cuda_tile.for missing upper bound operand")
							}
							if constDefs[op.Operands[1]] {
								t.Errorf("%s: cuda_tile.for upper bound %s is a compile-time constant (triggers tileiras unroll spills)", tc.name, op.Operands[1])
							}
						}
						if op.OpCode == "cuda_tile.load_view_tko" {
							switch {
							case strings.Contains(op.Attributes, "allow_tma = true"):
								tmaLoads++
								if !strings.Contains(op.Attributes, tc.wantTMALatency) {
									t.Errorf("%s: TMA load_view_tko attrs %q missing %q", tc.name, op.Attributes, tc.wantTMALatency)
								}
							case strings.Contains(op.Attributes, "allow_tma = false"):
								noTMALoads++
							default:
								t.Errorf("%s: load_view_tko missing explicit allow_tma hint: %q", tc.name, op.Attributes)
							}
						}
						for _, reg := range op.Regions {
							for _, blk := range reg.Blocks {
								walk(blk.Operations)
							}
						}
					}
				}
				walk(mod.Functions[0].Operations)

				if forLoops != 3 {
					t.Errorf("%s: cuda_tile.for count = %d, want 3 (expert, M, K)", tc.name, forLoops)
				}
				if tmaLoads != tc.wantTMALoads {
					t.Errorf("%s: TMA load_view_tko count = %d, want %d", tc.name, tmaLoads, tc.wantTMALoads)
				}
				if noTMALoads != tc.wantNoTMALoads {
					t.Errorf("%s: non-TMA load_view_tko count = %d, want %d", tc.name, noTMALoads, tc.wantNoTMALoads)
				}
			})
		}
	})

	t.Run("sass_classifier", func(t *testing.T) {
		dis := &sass.Disassembly{
			Functions: []*sass.Function{{
				Name: "m5_synth",
				Instructions: []sass.Instruction{
					{Opcode: "UTMALDG.2D.CTA_GROUP::1"},
					{Opcode: "UTMALDG.2D.CTA_GROUP::1"},
					{Opcode: "UTCHMMA.16832.BF16"},
					{Opcode: "STL.64"},
					{Opcode: "LDL.LU"},
					{Opcode: "LDL.64"},
					{Opcode: "LDG.E.U8"},
					{Opcode: "FFMA"},
				},
			}},
		}
		got := countM5SASS(dis)
		want := m5SASSStats{UTMALDG: 2, UTCMMA: 1, STL: 1, LDL: 2, Spills: 3, Narrow: 1, Total: 8}
		if got != want {
			t.Fatalf("countM5SASS = %+v, want %+v", got, want)
		}
	})
}

// TestM5PL20GPUGate is the env-gated GB300 (sm_103a) gate for M5 fused decode
// kernels (add_rmsnorm -> QKV, gate_up -> SwiGLU, grouped_matmul BF16/MXFP8):
//
//	CUDATEST_RUN_M5_GATE=1 go test -C nvidia -v -run TestM5PL20GPUGate ./x/ir/lower
//
// Skipped cleanly on host when CUDATEST_RUN_M5_GATE is unset. When enabled on
// GB300 (sm_103a), it compiles each M5 kernel to sm_103a CUBIN via tileiras,
// verifies .nv.host retention, disassembles via nvdisasm + isa/sass, reports
// exact STL/LDL spill counts and UTMALDG TMA load counts, and enforces a tight
// spill ceiling and UTMALDG > 0.
func TestM5PL20GPUGate(t *testing.T) {
	switch v := os.Getenv(m5GPUGateEnv); v {
	case "":
		t.Skipf("set %s=1 to run M5 GB300 GPU gate", m5GPUGateEnv)
	case "1":
	default:
		t.Fatalf("%s=%q (want \"1\" or unset)", m5GPUGateEnv, v)
	}

	bf16Spec := egraph.ScaleSpecBF16()
	mxfp8Spec := egraph.ScaleSpecMXFP8(egraph.ScaleStorageFlat, egraph.ScaleVec1X)

	kernels := []struct {
		name      string
		maxSpills int
		build     func() (*tileir.Module, error)
	}{
		{
			name:      "add_rmsnorm_qkv_bf16_m1_k960_n960",
			maxSpills: 16,
			build: func() (*tileir.Module, error) {
				return LowerFusedAddRMSNormProj(FusedAddRMSNormProj{
					Name:         "pl20_m5_add_rmsnorm_qkv",
					M:            1,
					N:            960,
					K:            960,
					InputDType:   BF16,
					OutputDType:  BF16,
					TransposeW:   true,
					SumPrecision: egraph.SumPrecisionBF16,
				})
			},
		},
		{
			name:      "gate_up_swiglu_bf16_m8_k960_n1920",
			maxSpills: 16,
			build: func() (*tileir.Module, error) {
				return LowerFusedGateUpSwiGLU(FusedGateUpSwiGLU{
					Name:         "pl20_m5_gate_up_swiglu",
					M:            8,
					N:            1920,
					K:            960,
					Scale:        &bf16Spec,
					OutputDType:  BF16,
					TransposeW:   true,
					PairedWeight: true,
				})
			},
		},
		{
			name:      "grouped_matmul_bf16_e4_k960_n960",
			maxSpills: 16,
			build: func() (*tileir.Module, error) {
				return LowerGroupedMatmul(GroupedMatmul{
					Name:          "pl20_m5_gmm_bf16",
					ActiveExperts: 4,
					N:             960,
					K:             960,
					Scale:         &bf16Spec,
					OutputDType:   BF16,
					TransposeW:    true,
				})
			},
		},
		{
			name:      "grouped_matmul_mxfp8_e4_k960_n960",
			maxSpills: 16,
			build: func() (*tileir.Module, error) {
				return LowerGroupedMatmul(GroupedMatmul{
					Name:          "pl20_m5_gmm_mxfp8",
					ActiveExperts: 4,
					N:             960,
					K:             960,
					Scale:         &mxfp8Spec,
					OutputDType:   F32,
					TransposeW:    true,
				})
			},
		},
	}

	nvdisasm := sass.NvdisasmSource{}
	for _, k := range kernels {
		t.Run(k.name, func(t *testing.T) {
			mod, err := k.build()
			if err != nil {
				t.Fatalf("build: %v", err)
			}
			ver := evalVersion(mod)
			bc, err := mod.EncodeBytecodeVersion(ver)
			if err != nil {
				t.Fatalf("EncodeBytecodeVersion: %v", err)
			}
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
			defer cancel()
			res, err := tileir.Assemble(ctx, bc,
				tileir.WithGPUName("sm_103"),
				tileir.WithOptLevel(3),
				tileir.WithRemarks("all"),
			)
			if err != nil {
				t.Fatalf("tileir.Assemble(sm_103): %v", err)
			}
			if err := CheckCubinRetainsNVHost(res.CUBIN); err != nil {
				t.Fatalf("CheckCubinRetainsNVHost: %v", err)
			}
			dis, err := nvdisasm.DisassembleCUBIN(res.CUBIN)
			if err != nil {
				t.Fatalf("nvdisasm.DisassembleCUBIN: %v", err)
			}
			st := countM5SASS(dis)
			t.Logf("%s: cubin=%dB total=%d UTMALDG=%d UTCMMA=%d STL=%d LDL=%d spills=%d narrow=%d",
				k.name, len(res.CUBIN), st.Total, st.UTMALDG, st.UTCMMA, st.STL, st.LDL, st.Spills, st.Narrow)
			if st.UTMALDG == 0 {
				t.Errorf("%s: UTMALDG = 0, want > 0", k.name)
			}
			if st.Spills > k.maxSpills {
				t.Errorf("%s: spills = %d (STL=%d, LDL=%d), want <= %d", k.name, st.Spills, st.STL, st.LDL, k.maxSpills)
			}
		})
	}
}
