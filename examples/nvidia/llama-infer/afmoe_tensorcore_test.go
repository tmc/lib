package main

import (
	"bytes"
	"errors"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
)

func TestAfmoeTensorCoreEmbeddedSource(t *testing.T) {
	src := AfmoeTensorCoreCUDA()
	if len(src) == 0 {
		t.Fatal("afmoeTensorCoreSource is empty")
	}

	wantKernels := []string{
		"afmoe_gemv_bf16_vec8",
		"afmoe_gemv_gate_up_bf16_vec8",
		"afmoe_gemv_mxfp8_vec16",
		"afmoe_mma_linear_tokens_bf16",
		"afmoe_grouped_moe_gate_up_mma_bf16",
		"afmoe_grouped_moe_down_mma_bf16",
		"afmoe_grouped_moe_gate_up_mxfp8",
	}
	gotNames := AfmoeTensorCoreKernelNames()
	if len(gotNames) != len(wantKernels) {
		t.Fatalf("AfmoeTensorCoreKernelNames returned %d kernels, want %d", len(gotNames), len(wantKernels))
	}
	for i, name := range wantKernels {
		if gotNames[i] != name {
			t.Errorf("kernel[%d] = %q, want %q", i, gotNames[i], name)
		}
		sig := "extern \"C\" __global__ void " + name
		if !strings.Contains(src, sig) {
			t.Errorf("afmoe_tensorcore.cu missing kernel signature %q", sig)
		}
	}

	requiredConstructs := []string{
		"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
		"uint4",
		"float4",
		"__shfl_down_sync",
		"afmoe_tc_e4m3_to_f32",
		"afmoe_tc_e8m0_to_f32",
		"afmoe_tc_swiglu",
	}
	for _, token := range requiredConstructs {
		if !strings.Contains(src, token) {
			t.Errorf("afmoe_tensorcore.cu missing required construct %q", token)
		}
	}

	if nvcc, err := exec.LookPath("nvcc"); err == nil {
		dir := t.TempDir()
		cuPath := filepath.Join(dir, "afmoe_tensorcore.cu")
		ptxPath := filepath.Join(dir, "afmoe_tensorcore.ptx")
		if err := os.WriteFile(cuPath, []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		var stderr bytes.Buffer
		cmd := exec.CommandContext(t.Context(), nvcc, "-arch=sm_80", "-ptx", "-o", ptxPath, cuPath)
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			t.Fatalf("nvcc -arch=sm_80 -ptx failed: %v\n%s", err, stderr.String())
		}
		ptxBytes, err := os.ReadFile(ptxPath)
		if err != nil {
			t.Fatal(err)
		}
		ptx := string(ptxBytes)
		if !strings.Contains(ptx, "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32") {
			t.Errorf("compiled PTX missing mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32")
		}
		for _, name := range wantKernels {
			if !strings.Contains(ptx, ".visible .entry "+name) {
				t.Errorf("compiled PTX missing entry %s", name)
			}
		}
	}
}

func TestAfmoeTensorCoreVec8AndMXFP8Parity(t *testing.T) {
	rng := rand.New(rand.NewPCG(42, 103))
	randBF16Slice := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = afmoeBF16(float32(rng.NormFloat64()) * scale)
		}
		return out
	}

	for _, tc := range []struct {
		name         string
		hidden       int
		intermediate int
	}{
		{"small_aligned", 64, 128},
		{"tail_unaligned", 70, 96},
		{"trinity_mini_ratio", 256, 768},
	} {
		t.Run(tc.name, func(t *testing.T) {
			x := randBF16Slice(tc.hidden, 0.5)
			gate := randBF16Slice(tc.intermediate*tc.hidden, 0.15)
			up := randBF16Slice(tc.intermediate*tc.hidden, 0.15)
			down := randBF16Slice(tc.hidden*tc.intermediate, 0.15)

			want, err := afmoeMLPFullF32(x, gate, up, down, 1, tc.hidden, tc.intermediate)
			if err != nil {
				t.Fatal(err)
			}
			act, got, err := SimulateVec8FusedGateUp(x, gate, up, down, tc.hidden, tc.intermediate)
			if err != nil {
				t.Fatal(err)
			}
			if len(act) != tc.intermediate || len(got) != tc.hidden {
				t.Fatalf("unexpected output lengths act=%d got=%d", len(act), len(got))
			}
			maxDiff, scale := maxAbsDiff(got, want)
			if maxDiff > 1e-2*scale {
				t.Fatalf("Vec8FusedGateUp mismatch: maxDiff=%g scale=%g", maxDiff, scale)
			}
		})
	}

	// Verify MXFP8 (E4M3 + E8M0 per-32 block scale) vectorized GEMV simulator.
	const rows, cols = 16, 64
	blocksPerRow := cols / 32
	wE4M3 := make([]uint8, rows*cols)
	sE8M0 := make([]uint8, rows*blocksPerRow)
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32((i%7)-3) * 0.25
	}
	for r := range rows {
		for b := range blocksPerRow {
			sE8M0[r*blocksPerRow+b] = uint8(126 + (r+b)%3) // 0.5, 1.0, 2.0
		}
		for c := range cols {
			// E4M3 code 0x38 = (+1)^0 * 2^(7-7) * (1 + 0/8) = 1.0
			// E4M3 code 0x40 = (+1)^0 * 2^(8-7) * (1 + 0/8) = 2.0
			if (r+c)%2 == 0 {
				wE4M3[r*cols+c] = 0x38
			} else {
				wE4M3[r*cols+c] = 0x40
			}
		}
	}
	mxfp8Out, err := SimulateVec16GemvMXFP8(wE4M3, sE8M0, x, rows, cols, true)
	if err != nil {
		t.Fatal(err)
	}
	for r := range rows {
		var want float32
		for c := range cols {
			wVal := float32(1.0)
			if (r+c)%2 == 1 {
				wVal = 2.0
			}
			scaleExp := int(sE8M0[r*blocksPerRow+(c/32)]) - 127
			scale := float32(math.Ldexp(1.0, scaleExp))
			want += (wVal * scale) * x[c]
		}
		want = afmoeBF16(want)
		if mxfp8Out[r] != want {
			t.Fatalf("row %d: got %g, want %g", r, mxfp8Out[r], want)
		}
	}
}

func TestAfmoeTensorCoreGroupedMoEParity(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 99))
	const (
		hidden       = 64
		intermediate = 32
		numExperts   = 16
		topK         = 4
	)
	randBF16Slice := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = afmoeBF16(float32(rng.NormFloat64()) * scale)
		}
		return out
	}

	router := randBF16Slice(numExperts*hidden, 0.25)
	bias := randBF16Slice(numExperts, 0.05)
	sharedGate := randBF16Slice(intermediate*hidden, 0.2)
	sharedUp := randBF16Slice(intermediate*hidden, 0.2)
	sharedDown := randBF16Slice(hidden*intermediate, 0.2)

	expertGate := make([][]float32, numExperts)
	expertUp := make([][]float32, numExperts)
	expertDown := make([][]float32, numExperts)
	for e := range numExperts {
		expertGate[e] = randBF16Slice(intermediate*hidden, 0.2)
		expertUp[e] = randBF16Slice(intermediate*hidden, 0.2)
		expertDown[e] = randBF16Slice(hidden*intermediate, 0.2)
	}

	for _, batchM := range []int{1, 8, 64} {
		for _, wide := range []bool{false, true} {
			name := "M1_decode"
			if batchM == 8 {
				name = "M8_speculative_verify"
			} else if batchM == 64 {
				name = "M64_prefill"
			}
			if wide {
				name += "_wideF32"
			} else {
				name += "_seqBF16"
			}
			t.Run(name, func(t *testing.T) {
				x := randBF16Slice(batchM*hidden, 0.5)

				// 1. Verify dense MLP MMA token batch parity against afmoeMLPFullF32.
				wantDense, err := afmoeMLPFullF32(x, sharedGate, sharedUp, sharedDown, batchM, hidden, intermediate)
				if err != nil {
					t.Fatal(err)
				}
				gateOut, err := SimulateMMALinearTokensBF16(sharedGate, x, intermediate, hidden, batchM, true)
				if err != nil {
					t.Fatal(err)
				}
				upOut, err := SimulateMMALinearTokensBF16(sharedUp, x, intermediate, hidden, batchM, true)
				if err != nil {
					t.Fatal(err)
				}
				act := make([]float32, batchM*intermediate)
				for i := range act {
					act[i] = afmoeSwiGLU(gateOut[i], upOut[i])
				}
				gotDense, err := SimulateMMALinearTokensBF16(sharedDown, act, hidden, intermediate, batchM, true)
				if err != nil {
					t.Fatal(err)
				}
				if diff, scale := maxAbsDiff(gotDense, wantDense); diff > 1e-5*scale {
					t.Fatalf("dense MMA M=%d mismatch: diff=%g scale=%g", batchM, diff, scale)
				}

				// 2. Verify Grouped MoE GEMM parity against afmoeMoELayerFullF32.
				wantMoE, err := afmoeMoELayerFullF32(
					x, router, bias,
					sharedGate, sharedUp, sharedDown,
					expertGate, expertUp, expertDown,
					batchM, hidden, intermediate, topK,
					true, 1e-20, 2.826, wide,
				)
				if err != nil {
					t.Fatal(err)
				}
				gotMoE, stats, err := SimulateGroupedMoEGateUpDown(
					x, router, bias,
					sharedGate, sharedUp, sharedDown,
					expertGate, expertUp, expertDown,
					batchM, hidden, intermediate, topK,
					true, 1e-20, 2.826, wide,
				)
				if err != nil {
					t.Fatal(err)
				}
				if stats.TotalRoutes != batchM*topK {
					t.Fatalf("TotalRoutes = %d, want %d", stats.TotalRoutes, batchM*topK)
				}
				if batchM == 1 && stats.ActiveExperts != topK {
					t.Fatalf("M=1 ActiveExperts = %d, want %d (Skipped=%d)", stats.ActiveExperts, topK, stats.SkippedExperts)
				}
				if stats.GateUpMMATiles == 0 || stats.DownMMATiles == 0 {
					t.Fatalf("expected non-zero MMA tiles: %+v", stats)
				}
				if diff, scale := maxAbsDiff(gotMoE, wantMoE); diff > 1e-5*scale {
					t.Fatalf("GroupedMoEGateUpDown M=%d mismatch: diff=%g scale=%g", batchM, diff, scale)
				}
			})
		}
	}
}

func TestAfmoeTensorCoreSM103TCGen05Plan(t *testing.T) {
	miniCfg := TrinityMiniAfmoeConfig()
	mxfp8Cfg := ExtendedMXFP8AfmoeConfig()

	for _, tc := range []struct {
		name     string
		cfg      *afmoeConfig
		batchM   int
		wantKind AfmoeTCGen05Kind
		wantTile int
	}{
		{"TrinityMini_BF16_M1_Decode", miniCfg, 1, AfmoeTCGen05KindF16, 16},
		{"TrinityMini_BF16_M8_Verify", miniCfg, 8, AfmoeTCGen05KindF16, 16},
		{"TrinityMini_BF16_M64_Prefill", miniCfg, 64, AfmoeTCGen05KindF16, 64},
		{"Extended_MXFP8_SM103_M1_Decode", mxfp8Cfg, 1, AfmoeTCGen05KindF8F6F4, 16},
		{"Extended_MXFP8_SM103_M8_Verify", mxfp8Cfg, 8, AfmoeTCGen05KindF8F6F4, 16},
		{"Extended_MXFP8_SM103_M64_Prefill", mxfp8Cfg, 64, AfmoeTCGen05KindF8F6F4, 64},
	} {
		t.Run(tc.name, func(t *testing.T) {
			plan, err := BuildAfmoeSM103TCGen05Plan(tc.cfg, tc.batchM)
			if err != nil {
				t.Fatal(err)
			}
			if plan.ArchTarget != "sm_103a" {
				t.Errorf("ArchTarget = %q, want sm_103a", plan.ArchTarget)
			}
			if plan.PrimaryKind != tc.wantKind {
				t.Errorf("PrimaryKind = %q, want %q", plan.PrimaryKind, tc.wantKind)
			}
			if plan.RouterKind != AfmoeTCGen05KindTF32 {
				t.Errorf("RouterKind = %q, want %q", plan.RouterKind, AfmoeTCGen05KindTF32)
			}
			if len(plan.DenseOps) != 10 {
				t.Fatalf("len(DenseOps) = %d, want 10", len(plan.DenseOps))
			}
			if plan.MaxTMEMCols == 0 || plan.MaxTMEMCols > 512 {
				t.Errorf("MaxTMEMCols = %d outside 1..512", plan.MaxTMEMCols)
			}
			if plan.MaxSharedBytes <= 0 || plan.MaxSharedBytes > 227*1024 {
				t.Errorf("MaxSharedBytes = %d outside 1..232448", plan.MaxSharedBytes)
			}

			for _, op := range append(append([]AfmoeTCGen05OpDesc{}, plan.DenseOps...), plan.RouterOp, plan.GroupedMoEGateUp, plan.GroupedMoEDown) {
				if op.TileM != 128 {
					t.Errorf("%s: TileM = %d, want 128", op.Name, op.TileM)
				}
				if op.Idesc == 0 {
					t.Errorf("%s: zero Idesc", op.Name)
				}
				// Verify CUTLASS UMMA descriptor bitfields: bit 4 (F32 accum), bits 24..28 (TileM/16 = 8).
				if (op.Idesc&(1<<4)) == 0 || ((op.Idesc>>24)&0x1f) != 8 {
					t.Errorf("%s: unexpected Idesc %#x", op.Name, op.Idesc)
				}
				// Verify 128B swizzle descriptor bits: bit 46 (version 1) and bits 61..63 (swizzle 2).
				if (op.SmemDescA&(1<<46)) == 0 || (op.SmemDescA>>61) != 2 {
					t.Errorf("%s: unexpected SmemDescA %#x", op.Name, op.SmemDescA)
				}
				if op.Kind == AfmoeTCGen05KindF8F6F4 {
					if op.TileK != 128 {
						t.Errorf("%s: MXFP8 TileK = %d, want 128", op.Name, op.TileK)
					}
					if op.TMEMScaleACol != op.TMEMAccumWidth || op.TMEMScaleBCol != op.TMEMAccumWidth+32 {
						t.Errorf("%s: MXFP8 TMEM scale columns = (%d, %d), want (%d, %d)",
							op.Name, op.TMEMScaleACol, op.TMEMScaleBCol, op.TMEMAccumWidth, op.TMEMAccumWidth+32)
					}
				}
			}

			if plan.GroupedMoEGateUp.GroupCount != tc.cfg.NumExperts || plan.GroupedMoEDown.GroupCount != tc.cfg.NumExperts {
				t.Errorf("GroupedMoE GroupCount = (%d, %d), want %d",
					plan.GroupedMoEGateUp.GroupCount, plan.GroupedMoEDown.GroupCount, tc.cfg.NumExperts)
			}
			if plan.DenseOps[0].TileN != tc.wantTile {
				t.Errorf("DenseOps[0].TileN = %d, want %d", plan.DenseOps[0].TileN, tc.wantTile)
			}
		})
	}

	if _, err := BuildAfmoeSM103TCGen05Plan(nil, 1); err == nil {
		t.Error("expected error for nil config")
	}
	if _, err := BuildAfmoeSM103TCGen05Plan(miniCfg, 0); err == nil {
		t.Error("expected error for batchM=0")
	}
}

func TestAfmoeTensorCoreKernelLaunchContracts(t *testing.T) {
	calls := 0
	k, err := ResolveAfmoeTensorCoreKernels(func(name string) (driver.Function, error) {
		calls++
		return driver.Function(calls), nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if calls != 7 || k.GemvBF16Vec8 != 1 || k.GroupedMoEGateUpMXFP8 != 7 {
		t.Fatalf("unexpected resolved handles: calls=%d %+v", calls, k)
	}

	if _, err := ResolveAfmoeTensorCoreKernels(nil); err == nil {
		t.Error("expected error for nil lookup")
	}
	lookupErr := errors.New("lookup failed")
	if _, err := ResolveAfmoeTensorCoreKernels(func(string) (driver.Function, error) {
		return 0, lookupErr
	}); !errors.Is(err, lookupErr) {
		t.Errorf("expected lookupErr, got %v", err)
	}

	const (
		hidden       = 16
		intermediate = 32
		tokens       = 8
		numExperts   = 4
		topK         = 2
		routes       = tokens * topK
	)
	x1 := afmoeCoreTestSlice[float32](t, 0x10000, hidden)
	act1 := afmoeCoreTestSlice[float32](t, 0x20000, intermediate)
	out1 := afmoeCoreTestSlice[float32](t, 0x30000, hidden)
	wGate := afmoeCoreTestWeight(t, 0x40000, intermediate*hidden)
	wUp := afmoeCoreTestWeight(t, 0x50000, intermediate*hidden)
	wDown := afmoeCoreTestWeight(t, 0x60000, hidden*intermediate)

	var launched int
	emit := func(_ *cudalaunch.Launcher, _ ...any) error {
		launched++
		return nil
	}

	if err := k.EmitGemvBF16Vec8(wDown, act1, out1, hidden, intermediate, true, emit); err != nil {
		t.Fatal(err)
	}
	if err := k.EmitGemvGateUpBF16Vec8(x1, wGate, wUp, act1, hidden, intermediate, emit); err != nil {
		t.Fatal(err)
	}

	wE4M3 := afmoeCoreTestSlice[uint8](t, 0x70000, hidden*intermediate)
	sE8M0 := afmoeCoreTestSlice[uint8](t, 0x80000, hidden*(intermediate/32))
	if err := k.EmitGemvMXFP8Vec16(wE4M3, sE8M0, act1, out1, hidden, intermediate, true, emit); err != nil {
		t.Fatal(err)
	}

	xBatch := afmoeCoreTestSlice[float32](t, 0x90000, tokens*hidden)
	outBatch := afmoeCoreTestSlice[float32](t, 0xa0000, tokens*intermediate)
	if err := k.EmitMMALinearTokensBF16(wGate, xBatch, outBatch, intermediate, hidden, tokens, true, emit); err != nil {
		t.Fatal(err)
	}

	gateTable := afmoeCoreTestSlice[uint64](t, 0xb0000, numExperts)
	upTable := afmoeCoreTestSlice[uint64](t, 0xc0000, numExperts)
	downTable := afmoeCoreTestSlice[uint64](t, 0xd0000, numExperts)
	gateS8Table := afmoeCoreTestSlice[uint64](t, 0xe0000, numExperts)
	upS8Table := afmoeCoreTestSlice[uint64](t, 0xf0000, numExperts)
	offsets := afmoeCoreTestSlice[int32](t, 0x100000, numExperts+1)
	slots := afmoeCoreTestSlice[int32](t, 0x110000, routes)
	routedAct := afmoeCoreTestSlice[float32](t, 0x120000, routes*intermediate)
	routedOut := afmoeCoreTestSlice[float32](t, 0x130000, routes*hidden)

	if err := k.EmitGroupedMoEGateUpMMABF16(xBatch, gateTable, upTable, offsets, slots, routedAct, hidden, intermediate, numExperts, topK, emit); err != nil {
		t.Fatal(err)
	}
	if err := k.EmitGroupedMoEDownMMABF16(routedAct, downTable, offsets, slots, routedOut, intermediate, hidden, numExperts, emit); err != nil {
		t.Fatal(err)
	}
	if err := k.EmitGroupedMoEGateUpMXFP8(xBatch, gateTable, gateS8Table, upTable, upS8Table, offsets, slots, routedAct, hidden, intermediate, numExperts, topK, emit); err != nil {
		t.Fatal(err)
	}
	if launched != 7 {
		t.Fatalf("launched = %d, want 7", launched)
	}
}
