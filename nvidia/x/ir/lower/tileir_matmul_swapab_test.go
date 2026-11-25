package lower

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func verifyTileIRBytecodeRoundTrip(t *testing.T, mod *tileir.Module) {
	t.Helper()
	if err := mod.CheckOpTable(); err != nil {
		t.Fatalf("CheckOpTable: %v", err)
	}
	if errs := mod.VerifyShapes(); len(errs) > 0 {
		t.Fatalf("VerifyShapes: %v", errs)
	}
	ver := evalVersion(mod)
	wantBC, err := mod.EncodeBytecodeVersion(ver)
	if err != nil {
		t.Fatalf("EncodeBytecodeVersion(%v): %v", ver, err)
	}
	parsed, err := tileir.ParseString(mod.String())
	if err != nil {
		t.Fatalf("ParseString: %v", err)
	}
	if gotBC, err := parsed.EncodeBytecodeVersion(ver); err != nil || !bytes.Equal(gotBC, wantBC) {
		t.Fatalf("bytecode round-trip mismatch: %v", err)
	}
	decoded, err := tileir.DecodeBytecodeBytes(wantBC)
	if err != nil {
		t.Fatalf("DecodeBytecodeBytes: %v", err)
	}
	if len(decoded.Functions) == 0 || decoded.Functions[0].BodyDecodeError != nil {
		t.Fatalf("decoded function error: %+v", decoded.Functions)
	}
}

func TestLowerMatmulSwapABAndPersistentParity(t *testing.T) {
	// Small-M decode shapes covering both BF16 (including TransposeB=true/false)
	// and MXFP8 (preserving transposed SA / block-scale semantics), comparing
	// Standard, SwapAB, and PersistentCTA schedules via CPU evaluator.
	cases := []struct {
		name       string
		dtype      string
		m, n, k    int
		bm, bn, bk int
		swapBN     int
		transposeB bool
		sms        int
	}{
		{"bf16_m1_n128_k128", "bf16", 1, 128, 128, 64, 64, 64, 32, false, 2},
		{"bf16_m8_n128_k128", "bf16", 8, 128, 128, 64, 64, 64, 32, false, 2},
		{"bf16_m16_n128_k128_tb", "bf16", 16, 128, 128, 64, 64, 64, 32, true, 2},
		{"bf16_m32_n192_k128", "bf16", 32, 192, 128, 64, 64, 64, 32, false, 2},
		{"mxfp8_m1_n128_k128", "mxfp8", 1, 128, 128, 128, 64, 128, 32, false, 2},
		{"mxfp8_m16_n256_k256", "mxfp8", 16, 256, 256, 128, 64, 128, 32, false, 2},
		{"mxfp8_m32_n256_k256_tb", "mxfp8", 32, 256, 256, 128, 64, 128, 32, true, 2},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			base := Matmul{
				Name:       tc.name,
				M:          tc.m,
				N:          tc.n,
				K:          tc.k,
				BM:         tc.bm,
				BN:         tc.bn,
				BK:         tc.bk,
				TransposeB: tc.transposeB,
				RequireTMA: true,
			}
			if tc.dtype == "bf16" {
				spec := egraph.ScaleSpecBF16()
				base.Scale = &spec
				base.OutputDType = BF16
			} else {
				spec := egraph.ScaleSpecMXFP8(egraph.ScaleStorageFlat, egraph.ScaleVec1X)
				base.Scale = &spec
				base.OutputDType = F32
				base.RuntimeK = true
			}

			stdMM := base
			stdMM.Name = tc.name + "_std"

			swapMM := base
			swapMM.Name = tc.name + "_swapab"
			swapMM.SwapAB = true
			swapMM.BN = tc.swapBN

			persMM := base
			persMM.Name = tc.name + "_persistent"
			persMM.PersistentCTA = true
			persMM.PersistentSMs = tc.sms
			persMM.OccupancyHint = ClampOccupancyHint(2, EstimateMatmulRegsPerCTA(persMM))

			persSwapMM := swapMM
			persSwapMM.Name = tc.name + "_persistent_swapab"
			persSwapMM.PersistentCTA = true
			persSwapMM.PersistentSMs = tc.sms
			persSwapMM.OccupancyHint = ClampOccupancyHint(2, EstimateMatmulRegsPerCTA(persSwapMM))

			variants := []struct {
				label string
				mm    Matmul
			}{
				{"std", stdMM},
				{"swapab", swapMM},
				{"persistent", persMM},
				{"persistent_swapab", persSwapMM},
			}

			seed := uint64(tc.m*1009 + tc.n*37 + tc.k*13)

			if tc.dtype == "bf16" {
				aBits, bBits := pl20BF16Data(tc.m, tc.n, tc.k, seed)
				// When TransposeB is true, bBits is [N, K] row-major; same length N*K.
				var stdOut []uint16
				for _, v := range variants {
					if err := v.mm.CheckTMA(); err != nil {
						t.Fatalf("%s CheckTMA: %v", v.label, err)
					}
					mod, err := LowerMatmul(v.mm)
					if err != nil {
						t.Fatalf("%s LowerMatmul: %v", v.label, err)
					}
					verifyTileIRBytecodeRoundTrip(t, mod)
					if v.mm.PersistentCTA {
						if got := opCount(mod.Functions[0].Operations, "cuda_tile.for", false); got != 1 {
							t.Fatalf("%s top-level cuda_tile.for = %d, want 1", v.label, got)
						}
						if got := opCount(mod.Functions[0].Operations, "cuda_tile.for", true); got != 2 {
							t.Fatalf("%s nested cuda_tile.for = %d, want 2 (outer work + inner K)", v.label, got)
						}
					}

					grid, err := v.mm.Grid()
					if err != nil {
						t.Fatalf("%s Grid: %v", v.label, err)
					}
					if v.mm.PersistentCTA && grid[0] > tc.sms {
						t.Fatalf("%s persistent grid[0]=%d exceeds sms=%d", v.label, grid[0], tc.sms)
					}
					const guard = 32
					const guardVal uint16 = 0xdead
					cBits := make([]uint16, tc.m*tc.n+guard)
					for i := tc.m * tc.n; i < len(cBits); i++ {
						cBits[i] = guardVal
					}
					if err := evalBlocks(mod, grid, nil, map[string]any{"C": cBits, "A": aBits, "B": bBits}); err != nil {
						t.Fatalf("%s evalBlocks: %v", v.label, err)
					}
					for i, gv := range cBits[tc.m*tc.n:] {
						if gv != guardVal {
							t.Fatalf("%s OOB write at guard[%d]: got 0x%04x", v.label, i, gv)
						}
					}
					if v.label == "std" {
						stdOut = cBits[:tc.m*tc.n]
						continue
					}
					for idx := range tc.m * tc.n {
						got := float64(cuda.BF16frombits(cBits[idx]))
						want := float64(cuda.BF16frombits(stdOut[idx]))
						if cBits[idx] != stdOut[idx] && math.Abs(got-want) > 1e-3+1e-2*math.Abs(want) {
							t.Fatalf("%s mismatch at C[%d]: got %v (0x%04x), std %v (0x%04x)",
								v.label, idx, got, cBits[idx], want, stdOut[idx])
						}
					}
				}
				return
			}

			// MXFP8 parity.
			a, b, sa, sb := pl20MXFP8Data(tc.m, tc.n, tc.k, seed)
			if tc.transposeB {
				// Re-layout sb for [N, ksStride] when TransposeB is true.
				ks := tc.k / 32
				ksStride := AlignScaleStride(ks)
				sbT := make([]uint8, tc.n*ksStride)
				nStride := AlignScaleStride(tc.n)
				for kb := range ks {
					for col := range tc.n {
						sbT[col*ksStride+kb] = sb[kb*nStride+col]
					}
				}
				sb = sbT
			}
			var stdOut []float32
			for _, v := range variants {
				if err := v.mm.CheckTMA(); err != nil {
					t.Fatalf("%s CheckTMA: %v", v.label, err)
				}
				mod, err := LowerMatmul(v.mm)
				if err != nil {
					t.Fatalf("%s LowerMatmul: %v", v.label, err)
				}
				verifyTileIRBytecodeRoundTrip(t, mod)
				if got := opCount(mod.Functions[0].Operations, "cuda_tile.mmaf_scaled", true); got != 1 {
					t.Fatalf("%s mmaf_scaled = %d, want 1", v.label, got)
				}

				grid, err := v.mm.Grid()
				if err != nil {
					t.Fatalf("%s Grid: %v", v.label, err)
				}
				const guard = 32
				cOut := make([]float32, tc.m*tc.n+guard)
				for i := tc.m * tc.n; i < len(cOut); i++ {
					cOut[i] = float32(math.NaN())
				}
				bufs := map[string]any{"C": cOut, "A": a, "B": b, "SA": sa, "SB": sb, "K": []int32{int32(tc.k)}}
				if err := evalBlocks(mod, grid, nil, bufs); err != nil {
					t.Fatalf("%s evalBlocks: %v", v.label, err)
				}
				for i, gv := range cOut[tc.m*tc.n:] {
					if !math.IsNaN(float64(gv)) {
						t.Fatalf("%s MXFP8 OOB write at guard[%d]: got %v", v.label, i, gv)
					}
				}
				if v.label == "std" {
					stdOut = cOut[:tc.m*tc.n]
					continue
				}
				for idx := range tc.m * tc.n {
					diff := math.Abs(float64(cOut[idx]) - float64(stdOut[idx]))
					tol := 1e-4 + 1e-5*math.Abs(float64(stdOut[idx]))
					if math.IsNaN(diff) || diff > tol {
						t.Fatalf("%s MXFP8 mismatch at C[%d]: got %v, std %v (diff=%.3g > tol=%.3g)",
							v.label, idx, cOut[idx], stdOut[idx], diff, tol)
					}
				}
			}
		})
	}
}

func TestSwapABMXFP8M1BNFloor(t *testing.T) {
	// Verify FA52's MXFP8 M=1 Swap-AB fix: BN is floored at >= 32 (never < 32)
	// across PL20 shapes and passes CPU evaluator parity.
	for _, n := range []int{960, 1920, 3840} {
		for _, k := range []int{960, 1920, 3840} {
			best := SelectBestMatmulSchedule("mxfp8", 1, n, k, 0)
			if best.Kind != ScheduleSwapAB || !best.Matmul.SwapAB {
				t.Fatalf("MXFP8 M=1 N=%d K=%d selected %s (SwapAB=%v), want %s",
					n, k, best.Kind, best.Matmul.SwapAB, ScheduleSwapAB)
			}
			if best.Matmul.BN < 32 {
				t.Fatalf("MXFP8 M=1 N=%d K=%d SwapAB BN=%d, want >= 32", n, k, best.Matmul.BN)
			}
		}
	}

	// Verify full CPU evaluator parity for M=1 MXFP8 SwapAB with BN=32 (both
	// SplitK=1 and SplitKWorkspace).
	best := SelectBestMatmulSchedule("mxfp8", 1, 960, 960, 0)
	if best.Matmul.BN < 32 {
		t.Fatalf("MXFP8 M=1 N=960 K=960 SwapAB BN=%d, want >= 32", best.Matmul.BN)
	}
	if err := best.Matmul.CheckTMA(); err != nil {
		t.Fatalf("CheckTMA: %v", err)
	}
	mod1, err := LowerMatmul(best.Matmul)
	if err != nil {
		t.Fatalf("LowerMatmul: %v", err)
	}
	verifyTileIRBytecodeRoundTrip(t, mod1)

	grid1, err := best.Matmul.Grid()
	if err != nil {
		t.Fatalf("Grid: %v", err)
	}
	a, b, sa, sb := pl20MXFP8Data(1, 960, 960, 0xface01)
	cOut := make([]float32, 960)
	evalNTiles := []int{0, grid1[1] - 1}
	var stage1Blks, stage2Blks [][3]int
	for _, by := range evalNTiles {
		stage2Blks = append(stage2Blks, [3]int{0, by, 0})
		for bz := range grid1[2] {
			stage1Blks = append(stage1Blks, [3]int{0, by, bz})
		}
	}
	if best.Matmul.SplitK > 1 && best.Matmul.SplitKWorkspace {
		mod2, err := LowerSplitKReduce(best.Matmul)
		if err != nil {
			t.Fatalf("LowerSplitKReduce: %v", err)
		}
		verifyTileIRBytecodeRoundTrip(t, mod2)
		grid2, err := best.Matmul.ReduceGrid()
		if err != nil {
			t.Fatalf("ReduceGrid: %v", err)
		}
		wBuf := make([]float32, best.Matmul.SplitKWorkspaceElements())
		if err := evalBlocks(mod1, grid1, stage1Blks, map[string]any{
			"W": wBuf, "A": a, "B": b, "SA": sa, "SB": sb, "K": []int32{960},
		}); err != nil {
			t.Fatalf("evalBlocks stage1: %v", err)
		}
		if err := evalBlocks(mod2, grid2, stage2Blks, map[string]any{"C": cOut, "W": wBuf}); err != nil {
			t.Fatalf("evalBlocks stage2: %v", err)
		}
	} else {
		bufs := map[string]any{
			"C": cOut, "A": a, "B": b, "SA": sa, "SB": sb, "K": []int32{960},
		}
		if best.Matmul.UsesSingleLaunchSplitK() {
			bufs["W"] = make([]float32, best.Matmul.SplitKWorkspaceElements())
			bufs["S"] = make([]int32, best.Matmul.SplitKSemaphoreElements())
		}
		if err := evalBlocks(mod1, grid1, stage1Blks, bufs); err != nil {
			t.Fatalf("evalBlocks: %v", err)
		}
	}
	for _, by := range evalNTiles {
		c0 := by * best.Matmul.BM
		c1 := min(c0+best.Matmul.BM, 960)
		for _, col := range []int{c0, (c0 + c1) / 2, c1 - 1} {
			ref := mxfp8DotRef(a, b, sa, sb, 1, 960, 960, 0, col)
			got := float64(cOut[col])
			tol := 1e-3 + 1e-4*math.Abs(ref)
			if math.IsNaN(got) || math.Abs(got-ref) > tol {
				t.Fatalf("MXFP8 M=1 SwapAB BN=%d C[0,%d] = %v, ref=%v", best.Matmul.BN, col, got, ref)
			}
		}
	}
}

func TestPL20DecodeCostModelAndLowering(t *testing.T) {
	// PL20 decode shapes: M in {1, 8, 16, 32, 128}, N/K in {960, 1920, 3840},
	// targeting GB300 Max-Q (152 SMs).
	ms := []int{1, 8, 16, 32, 128}
	nks := []int{960, 1920, 3840}
	dtypes := []string{"bf16", "mxfp8"}

	for _, dtype := range dtypes {
		for _, mDim := range ms {
			for _, nDim := range nks {
				for _, kDim := range nks {
					name := fmt.Sprintf("%s_m%d_n%d_k%d", dtype, mDim, nDim, kDim)
					t.Run(name, func(t *testing.T) {
						cands := CompareMatmulSchedules(dtype, mDim, nDim, kDim, 0)
						if len(cands) < 2 {
							t.Fatalf("expected >= 2 schedule candidates, got %d", len(cands))
						}
						best := SelectBestMatmulSchedule(dtype, mDim, nDim, kDim, 0)
						if best.Kind != cands[0].Kind {
							t.Fatalf("SelectBestMatmulSchedule kind=%s != cands[0]=%s", best.Kind, cands[0].Kind)
						}

						// Every candidate must respect GB300 152 SMs and safe occupancy.
						for _, c := range cands {
							if c.Cost.EffectiveSMs != 152 {
								t.Fatalf("%s EffectiveSMs = %d, want 152", c.Kind, c.Cost.EffectiveSMs)
							}
							if c.Kind == SchedulePersistentCTA && c.Cost.Grid[0] > 152 {
								t.Fatalf("PersistentCTA grid[0] = %d, want <= 152", c.Cost.Grid[0])
							}
							if c.Matmul.OccupancyHint > 0 {
								wantOcc := ClampOccupancyHint(c.Matmul.OccupancyHint, EstimateMatmulRegsPerCTA(c.Matmul))
								if c.Matmul.OccupancyHint > wantOcc {
									t.Fatalf("%s OccupancyHint=%d exceeds clamped %d", c.Kind, c.Matmul.OccupancyHint, wantOcc)
								}
							}
						}

						// For M <= 32, SwapAB must win (lower wasted MMA ops and register pressure).
						if mDim <= 32 {
							if best.Kind != ScheduleSwapAB {
								t.Fatalf("best schedule for M=%d = %s (score=%.3g), want %s (cands=%+v)",
									mDim, best.Kind, best.Cost.Score, ScheduleSwapAB, cands)
							}
							if !best.Matmul.SwapAB {
								t.Fatalf("best SwapAB candidate has SwapAB=false")
							}
							if dtype == "bf16" && best.Matmul.BM < 64 {
								t.Fatalf("BF16 SwapAB BM=%d, want >= 64", best.Matmul.BM)
							}
							if dtype == "mxfp8" && (best.Matmul.BM < 128 || best.Matmul.BK < 128) {
								t.Fatalf("MXFP8 SwapAB tile=%dx%dx%d, want BM>=128 BK>=128", best.Matmul.BM, best.Matmul.BN, best.Matmul.BK)
							}
							if dtype == "mxfp8" && best.Matmul.BN < 32 {
								t.Fatalf("MXFP8 SwapAB BN=%d for M=%d, want >= 32", best.Matmul.BN, mDim)
							}
							if best.Matmul.BN > 32 {
								t.Fatalf("SwapAB BN=%d for M=%d, want <= 32", best.Matmul.BN, mDim)
							}
						} else {
							// For M = 128, M already fills BM; SwapAB must NOT be selected.
							if best.Kind == ScheduleSwapAB {
								t.Fatalf("M=%d unexpectedly selected SwapAB", mDim)
							}
						}

						// Lower and bytecode-round-trip the selected best schedule on representative K=960/1920/3840.
						if nDim == kDim {
							if err := best.Matmul.CheckTMA(); err != nil {
								t.Fatalf("best CheckTMA: %v", err)
							}
							mod, err := LowerMatmul(best.Matmul)
							if err != nil {
								t.Fatalf("best LowerMatmul: %v", err)
							}
							verifyTileIRBytecodeRoundTrip(t, mod)
						}
					})
				}
			}
		}
	}

	// Verify PersistentCTA wins when totalTiles > 152 SMs (e.g. prefill M=2048).
	t.Run("prefill_selects_persistent_cta", func(t *testing.T) {
		best := SelectBestMatmulSchedule("bf16", 2048, 960, 3840, 0)
		if best.Kind != SchedulePersistentCTA {
			t.Fatalf("BF16 M=2048 N=960 K=3840 selected %s, want %s", best.Kind, SchedulePersistentCTA)
		}
		grid, err := best.Matmul.Grid()
		if err != nil {
			t.Fatalf("Grid: %v", err)
		}
		if grid != [3]int{152, 1, 1} {
			t.Fatalf("PersistentCTA grid = %v, want [152 1 1]", grid)
		}
		mod, err := LowerMatmul(best.Matmul)
		if err != nil {
			t.Fatalf("LowerMatmul(PersistentCTA): %v", err)
		}
		verifyTileIRBytecodeRoundTrip(t, mod)
	})

	// Verify PersistentCTA respects ClampOccupancyHint register safety.
	t.Run("persistent_cta_occupancy_safety", func(t *testing.T) {
		spec := egraph.ScaleSpecMXFP8(egraph.ScaleStorageFlat, egraph.ScaleVec1X)
		unsafe := Matmul{
			Name:                "pers_occ_unsafe",
			M:                   128,
			N:                   960,
			K:                   960,
			BM:                  128,
			BN:                  64,
			BK:                  128,
			Scale:               &spec,
			RuntimeK:            true,
			PersistentCTA:       true,
			PersistentSMs:       152,
			OccupancyHint:       4,
			EstimatedRegsPerCTA: 24000, // > 65536 / 4 = 16384
		}
		if _, err := LowerMatmul(unsafe); !errors.Is(err, ErrTileIRUnsupported) {
			t.Fatalf("LowerMatmul(unsafe persistent occupancy) = %v, want ErrTileIRUnsupported", err)
		}
		safe := unsafe
		safe.Name = "pers_occ_safe"
		safe.OccupancyHint = ClampOccupancyHint(unsafe.OccupancyHint, EstimateMatmulRegsPerCTA(unsafe))
		if safe.OccupancyHint != 2 {
			t.Fatalf("clamped occupancy = %d, want 2", safe.OccupancyHint)
		}
		mod, err := LowerMatmul(safe)
		if err != nil {
			t.Fatalf("LowerMatmul(safe persistent occupancy): %v", err)
		}
		verifyTileIRBytecodeRoundTrip(t, mod)
	})
}

func TestLowerMatmulPL20SwapABSplitKAndPersistentParity(t *testing.T) {
	// Verify CPU-evaluator parity on real non-power-of-two PL20 decode shapes
	// (N=960, K=960) for SwapAB+SplitK (selected by cost model, including
	// SplitKWorkspace) on first and last N-tiles across all SplitK slices, plus
	// full-grid PersistentCTA+SplitK parity.
	cases := []struct {
		dtype   string
		m, n, k int
	}{
		{"bf16", 1, 960, 960},
		{"bf16", 8, 960, 960},
		{"mxfp8", 1, 960, 960},
		{"mxfp8", 8, 960, 960},
	}

	for _, tc := range cases {
		t.Run(fmt.Sprintf("%s_m%d_n%d_k%d", tc.dtype, tc.m, tc.n, tc.k), func(t *testing.T) {
			t.Parallel()
			best := SelectBestMatmulSchedule(tc.dtype, tc.m, tc.n, tc.k, 0)
			if best.Kind != ScheduleSwapAB {
				t.Fatalf("SelectBestMatmulSchedule = %s, want %s", best.Kind, ScheduleSwapAB)
			}
			mm := best.Matmul
			mod1, err := LowerMatmul(mm)
			if err != nil {
				t.Fatalf("LowerMatmul(%s): %v", mm.Name, err)
			}
			verifyTileIRBytecodeRoundTrip(t, mod1)
			grid1, err := mm.Grid()
			if err != nil {
				t.Fatalf("Grid(%s): %v", mm.Name, err)
			}

			evalNTiles := []int{0}
			if grid1[1] > 1 {
				evalNTiles = append(evalNTiles, grid1[1]-1)
			}
			var stage1Blks, stage2Blks [][3]int
			for _, by := range evalNTiles {
				stage2Blks = append(stage2Blks, [3]int{0, by, 0})
				for bz := range grid1[2] {
					stage1Blks = append(stage1Blks, [3]int{0, by, bz})
				}
			}

			useWS := mm.SplitK > 1 && mm.SplitKWorkspace
			var mod2 *tileir.Module
			var grid2 [3]int
			if useWS {
				mod2, err = LowerSplitKReduce(mm)
				if err != nil {
					t.Fatalf("LowerSplitKReduce(%s): %v", mm.Name, err)
				}
				verifyTileIRBytecodeRoundTrip(t, mod2)
				grid2, err = mm.ReduceGrid()
				if err != nil {
					t.Fatalf("ReduceGrid(%s): %v", mm.Name, err)
				}
			}

			seed := uint64(tc.m*31337 + tc.n*17 + tc.k)
			if tc.dtype == "bf16" {
				aBits, bBits := pl20BF16Data(tc.m, tc.n, tc.k, seed)
				cBits := make([]uint16, tc.m*tc.n)
				if useWS {
					wBuf := make([]float32, mm.SplitKWorkspaceElements())
					if err := evalBlocks(mod1, grid1, stage1Blks, map[string]any{"W": wBuf, "A": aBits, "B": bBits}); err != nil {
						t.Fatalf("evalBlocks stage1(%s): %v", mm.Name, err)
					}
					if err := evalBlocks(mod2, grid2, stage2Blks, map[string]any{"C": cBits, "W": wBuf}); err != nil {
						t.Fatalf("evalBlocks stage2(%s): %v", mm.Name, err)
					}
				} else {
					bufs := map[string]any{"C": cBits, "A": aBits, "B": bBits}
					if mm.UsesSingleLaunchSplitK() {
						bufs["W"] = make([]float32, mm.SplitKWorkspaceElements())
						bufs["S"] = make([]int32, mm.SplitKSemaphoreElements())
					}
					if err := evalBlocks(mod1, grid1, stage1Blks, bufs); err != nil {
						t.Fatalf("evalBlocks(%s): %v", mm.Name, err)
					}
				}
				for _, by := range evalNTiles {
					c0 := by * mm.BM
					c1 := min(c0+mm.BM, tc.n)
					for _, col := range []int{c0, (c0 + c1) / 2, c1 - 1} {
						for row := range tc.m {
							ref := bf16DotRef(aBits, bBits, tc.n, tc.k, row, col)
							got := float64(cuda.BF16frombits(cBits[row*tc.n+col]))
							tol := 0.05 + 0.05*math.Abs(ref)
							if math.IsNaN(got) || math.Abs(got-ref) > tol {
								t.Fatalf("%s BF16 C[%d,%d] = %v, ref=%v (tol=%.3g)", mm.Name, row, col, got, ref, tol)
							}
						}
					}
				}
				return
			}

			a, b, sa, sb := pl20MXFP8Data(tc.m, tc.n, tc.k, seed)
			cOut := make([]float32, tc.m*tc.n)
			if useWS {
				wBuf := make([]float32, mm.SplitKWorkspaceElements())
				if err := evalBlocks(mod1, grid1, stage1Blks, map[string]any{
					"W": wBuf, "A": a, "B": b, "SA": sa, "SB": sb, "K": []int32{int32(tc.k)},
				}); err != nil {
					t.Fatalf("evalBlocks stage1(%s): %v", mm.Name, err)
				}
				if err := evalBlocks(mod2, grid2, stage2Blks, map[string]any{"C": cOut, "W": wBuf}); err != nil {
					t.Fatalf("evalBlocks stage2(%s): %v", mm.Name, err)
				}
			} else {
				bufs := map[string]any{"C": cOut, "A": a, "B": b, "SA": sa, "SB": sb, "K": []int32{int32(tc.k)}}
				if mm.UsesSingleLaunchSplitK() {
					bufs["W"] = make([]float32, mm.SplitKWorkspaceElements())
					bufs["S"] = make([]int32, mm.SplitKSemaphoreElements())
				}
				if err := evalBlocks(mod1, grid1, stage1Blks, bufs); err != nil {
					t.Fatalf("evalBlocks(%s): %v", mm.Name, err)
				}
			}
			for _, by := range evalNTiles {
				c0 := by * mm.BM
				c1 := min(c0+mm.BM, tc.n)
				for _, col := range []int{c0, (c0 + c1) / 2, c1 - 1} {
					for row := range tc.m {
						ref := mxfp8DotRef(a, b, sa, sb, tc.m, tc.n, tc.k, row, col)
						got := float64(cOut[row*tc.n+col])
						tol := 1e-3 + 1e-4*math.Abs(ref)
						if math.IsNaN(got) || math.Abs(got-ref) > tol {
							t.Fatalf("%s MXFP8 C[%d,%d] = %v, ref=%v (tol=%.3g)", mm.Name, row, col, got, ref, tol)
						}
					}
				}
			}
		})
	}

	// Also verify full-grid PersistentCTA + SwapAB + SplitK parity on a compact shape.
	t.Run("persistent_swapab_splitk_full_grid", func(t *testing.T) {
		spec := egraph.ScaleSpecMXFP8(egraph.ScaleStorageFlat, egraph.ScaleVec1X)
		mm := Matmul{
			Name:          "pers_swapab_splitk_mxfp8",
			M:             8,
			N:             256,
			K:             256,
			BM:            128,
			BN:            32,
			BK:            128,
			Scale:         &spec,
			OutputDType:   F32,
			RuntimeK:      true,
			SwapAB:        true,
			SplitK:        2,
			PersistentCTA: true,
			PersistentSMs: 2,
			RequireTMA:    true,
		}
		mm.OccupancyHint = ClampOccupancyHint(2, EstimateMatmulRegsPerCTA(mm))
		mod, err := LowerMatmul(mm)
		if err != nil {
			t.Fatalf("LowerMatmul: %v", err)
		}
		verifyTileIRBytecodeRoundTrip(t, mod)
		grid, err := mm.Grid()
		if err != nil {
			t.Fatalf("Grid: %v", err)
		}
		if grid != [3]int{2, 1, 1} {
			t.Fatalf("grid = %v, want [2 1 1]", grid)
		}
		a, b, sa, sb := pl20MXFP8Data(mm.M, mm.N, mm.K, 0x9999)
		cOut := make([]float32, mm.M*mm.N)
		wBuf := make([]float32, mm.SplitKWorkspaceElements())
		sem := make([]int32, mm.SplitKSemaphoreElements())
		for i := range cOut {
			cOut[i] = float32(math.NaN())
		}
		for i := range wBuf {
			wBuf[i] = float32(math.NaN())
		}
		bufs := map[string]any{"C": cOut, "A": a, "B": b, "SA": sa, "SB": sb, "K": []int32{int32(mm.K)}, "W": wBuf, "S": sem}
		if err := evalBlocks(mod, grid, nil, bufs); err != nil {
			t.Fatalf("evalBlocks: %v", err)
		}
		for i, v := range sem {
			if v != 0 {
				t.Fatalf("Persistent+SwapAB+SplitK semaphore[%d] = %d, want 0", i, v)
			}
		}
		for row := range mm.M {
			for col := range mm.N {
				ref := mxfp8DotRef(a, b, sa, sb, mm.M, mm.N, mm.K, row, col)
				got := float64(cOut[row*mm.N+col])
				tol := 1e-3 + 1e-4*math.Abs(ref)
				if math.IsNaN(got) || math.Abs(got-ref) > tol {
					t.Fatalf("Persistent+SwapAB+SplitK MXFP8 C[%d,%d] = %v, ref=%v (tol=%.3g)", row, col, got, ref, tol)
				}
			}
		}
	})
}
