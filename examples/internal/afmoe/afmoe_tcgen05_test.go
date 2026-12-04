package afmoe

import (
	"bytes"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"unsafe"
)

func TestAfmoeTMADescriptor2DAnd3D(t *testing.T) {
	var zero AfmoeTMATensorMap
	if unsafe.Sizeof(zero) != 128 || len(zero) != 128 {
		t.Fatalf("AfmoeTMATensorMap size = %d (len %d), want 128", unsafe.Sizeof(zero), len(zero))
	}
	if err := zero.Validate(); err == nil {
		t.Error("expected validation error on zero AfmoeTMATensorMap")
	}

	// 1. Verify all 4 swizzle modes on 2D descriptors.
	for _, tc := range []struct {
		name       string
		dtype      AfmoeTMADataType
		rows, cols uint64
		boxR, boxC uint32
		swizzle    AfmoeTMASwizzle
		l2         AfmoeTMAL2Promo
		wantSpan   int
	}{
		{"BF16_SwizzleNone", TMADataBFloat16, 2048, 2048, 16, 64, SwizzleNone, L2PromoNone, 0},
		{"BF16_Swizzle32B", TMADataBFloat16, 2048, 2048, 16, 16, Swizzle32B, L2Promo64B, 32},
		{"BF16_Swizzle64B", TMADataBFloat16, 2048, 2048, 32, 32, Swizzle64B, L2Promo128B, 64},
		{"MXFP8_Swizzle128B", TMADataUInt8, 4096, 4096, 64, 128, Swizzle128B, L2Promo256B, 128},
	} {
		t.Run("2D_"+tc.name, func(t *testing.T) {
			if tc.swizzle.ByteSpan() != tc.wantSpan {
				t.Fatalf("ByteSpan() = %d, want %d", tc.swizzle.ByteSpan(), tc.wantSpan)
			}
			elemBytes := uint64(tc.dtype.ElemBytes())
			strideRow := tc.cols * elemBytes
			addr := uint64(0x7f0000100000)

			tm, err := BuildAfmoeTMADescriptor2D(
				addr, tc.dtype,
				tc.rows, tc.cols, strideRow,
				tc.boxR, tc.boxC,
				1, 1,
				tc.swizzle, tc.l2,
			)
			if err != nil {
				t.Fatalf("BuildAfmoeTMADescriptor2D failed: %v", err)
			}
			if err := tm.Validate(); err != nil {
				t.Fatalf("Validate failed: %v", err)
			}
			if tm.GlobalAddress() != addr {
				t.Errorf("GlobalAddress = %#x, want %#x", tm.GlobalAddress(), addr)
			}
			if tm.Rank() != 2 {
				t.Errorf("Rank = %d, want 2", tm.Rank())
			}
			if tm.DataType() != tc.dtype {
				t.Errorf("DataType = %v, want %v", tm.DataType(), tc.dtype)
			}
			if tm.Swizzle() != tc.swizzle {
				t.Errorf("Swizzle = %v, want %v", tm.Swizzle(), tc.swizzle)
			}
			if tm.L2Promotion() != tc.l2 {
				t.Errorf("L2Promotion = %v, want %v", tm.L2Promotion(), tc.l2)
			}
			if gotDims := tm.GlobalDims(); gotDims != [3]uint64{tc.cols, tc.rows, 1} {
				t.Errorf("GlobalDims = %v, want [%d %d 1]", gotDims, tc.cols, tc.rows)
			}
			if gotStrides := tm.GlobalStrides(); gotStrides != [2]uint64{strideRow, 0} {
				t.Errorf("GlobalStrides = %v, want [%d 0]", gotStrides, strideRow)
			}
			if gotBox := tm.BoxDims(); gotBox != [3]uint32{tc.boxC, tc.boxR, 1} {
				t.Errorf("BoxDims = %v, want [%d %d 1]", gotBox, tc.boxC, tc.boxR)
			}
			if gotES := tm.ElemStrides(); gotES != [3]uint32{1, 1, 1} {
				t.Errorf("ElemStrides = %v, want [1 1 1]", gotES)
			}
			wantTx := uint64(tc.boxR) * uint64(tc.boxC) * elemBytes
			if tm.TransactionBytes() != wantTx {
				t.Errorf("TransactionBytes = %d, want %d", tm.TransactionBytes(), wantTx)
			}
			words := tm.Words()
			if words[0] != addr {
				t.Errorf("Words()[0] = %#x, want %#x", words[0], addr)
			}
		})
	}

	// 2. Verify 3D MoE expert stack descriptor [NumExperts=128, N=1536, K=4096].
	const (
		numExperts = 128
		dimN       = 1536
		dimK       = 4096
		addr3D     = uint64(0x7f0000800000)
	)
	strideN := uint64(dimK) // 1B MXFP8 E4M3 elements
	strideExpert := uint64(dimN) * strideN
	tm3D, err := BuildAfmoeTMADescriptor3D(
		addr3D, TMADataUInt8,
		numExperts, dimN, dimK,
		strideN, strideExpert,
		1, 64, 128,
		[3]uint32{1, 1, 1},
		Swizzle128B, L2Promo128B,
	)
	if err != nil {
		t.Fatalf("BuildAfmoeTMADescriptor3D failed: %v", err)
	}
	if err := tm3D.Validate(); err != nil {
		t.Fatalf("tm3D.Validate failed: %v", err)
	}
	if tm3D.Rank() != 3 {
		t.Errorf("tm3D.Rank = %d, want 3", tm3D.Rank())
	}
	if gotDims := tm3D.GlobalDims(); gotDims != [3]uint64{dimK, dimN, numExperts} {
		t.Errorf("tm3D.GlobalDims = %v, want [%d %d %d]", gotDims, dimK, dimN, numExperts)
	}
	if gotStrides := tm3D.GlobalStrides(); gotStrides != [2]uint64{strideN, strideExpert} {
		t.Errorf("tm3D.GlobalStrides = %v, want [%d %d]", gotStrides, strideN, strideExpert)
	}
	if gotBox := tm3D.BoxDims(); gotBox != [3]uint32{128, 64, 1} {
		t.Errorf("tm3D.BoxDims = %v, want [128 64 1]", gotBox)
	}
	if (tm3D.SmemSwizzleDescriptor() >> 61) != 2 {
		t.Errorf("tm3D.SmemSwizzleDescriptor layout bits = %d, want 2 (128B swizzle)", tm3D.SmemSwizzleDescriptor()>>61)
	}

	// 3. Error handling on unaligned addresses, strides, box dims, and element strides.
	if _, err := BuildAfmoeTMADescriptor2D(0x1004, TMADataBFloat16, 128, 128, 256, 16, 16, 1, 1, Swizzle32B, L2PromoNone); err == nil {
		t.Error("expected error for unaligned global address 0x1004")
	}
	if _, err := BuildAfmoeTMADescriptor2D(0, TMADataBFloat16, 128, 128, 256, 16, 16, 1, 1, Swizzle32B, L2PromoNone); err == nil {
		t.Error("expected error for zero global address")
	}
	if _, err := BuildAfmoeTMADescriptor2D(0x1000, TMADataBFloat16, 128, 128, 260, 16, 16, 1, 1, Swizzle32B, L2PromoNone); err == nil {
		t.Error("expected error for unaligned row stride 260")
	}
	if _, err := BuildAfmoeTMADescriptor2D(0x1000, TMADataBFloat16, 128, 128, 128, 16, 16, 1, 1, Swizzle32B, L2PromoNone); err == nil {
		t.Error("expected error for row stride smaller than cols*elemBytes")
	}
	if _, err := BuildAfmoeTMADescriptor2D(0x1000, TMADataBFloat16, 128, 128, 256, 16, 64, 1, 1, Swizzle32B, L2PromoNone); err == nil {
		t.Error("expected error when inner box byte width (128B) exceeds Swizzle32B (32B)")
	}
	if _, err := BuildAfmoeTMADescriptor2D(0x1000, TMADataBFloat16, 128, 128, 256, 16, 16, 0, 1, Swizzle32B, L2PromoNone); err == nil {
		t.Error("expected error for element stride 0")
	}
	if _, err := BuildAfmoeTMADescriptor3D(0x1000, TMADataUInt8, 128, 64, 64, 64, 4096+8, 1, 16, 32, [3]uint32{1, 1, 1}, Swizzle32B, L2PromoNone); err == nil {
		t.Error("expected error for unaligned 3D expert stride")
	}
}

func TestAfmoeTCGen05PTXEmission(t *testing.T) {
	// 1. Verify embedded CUDA source and kernel signatures.
	cuSrc := AfmoeTCGen05CUDA()
	if len(cuSrc) == 0 {
		t.Fatal("AfmoeTCGen05CUDA() returned empty source")
	}
	wantKernels := []string{
		"afmoe_tcgen05_mxfp8_gemm",
		"afmoe_tcgen05_grouped_moe_swish_glu",
		"afmoe_tma_2d_prefetch_bf16",
	}
	gotKernels := AfmoeTCGen05KernelNames()
	if len(gotKernels) != len(wantKernels) {
		t.Fatalf("AfmoeTCGen05KernelNames() = %v, want %v", gotKernels, wantKernels)
	}
	for i, kname := range wantKernels {
		if gotKernels[i] != kname {
			t.Errorf("kernel[%d] = %q, want %q", i, gotKernels[i], kname)
		}
		if !strings.Contains(cuSrc, "extern \"C\" __global__ void "+kname) {
			t.Errorf("afmoe_tcgen05.cu missing kernel entry %s", kname)
		}
	}
	for _, construct := range []string{
		"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32",
		"tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale",
		"tcgen05.ld.sync.aligned.32x32b.x8.b32",
		"tcgen05.wait::ld.sync.aligned",
		"tcgen05.dealloc.cta_group::1.sync.aligned.b32",
		"cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes",
		"if (*d_fault != 0) return;",
	} {
		if !strings.Contains(cuSrc, construct) {
			t.Errorf("afmoe_tcgen05.cu missing construct %q", construct)
		}
	}

	// 2. Verify EmitAfmoeTCGen05PTX across parameterized configs and tile shapes.
	configs := []*afmoeConfig{
		NewTrinityMiniConfig(),
		NewAfmoeExtendedConfig(64, 4096, 12288, 1536, 64, 8, "mxfp8"),
	}
	for _, cfg := range configs {
		for _, tile := range [][3]int{
			{64, 64, 32},
			{128, 64, 64},
			{128, 128, 128},
		} {
			ptx, err := EmitAfmoeTCGen05PTX(cfg, tile[0], tile[1], tile[2])
			if err != nil {
				t.Fatalf("EmitAfmoeTCGen05PTX(%s, %v) failed: %v", cfg.DType, tile, err)
			}
			if n := strings.Count(ptx, "mbarrier.init."); n != 1 {
				t.Fatalf("config %s, tile %v: got %d barrier initializers, want 1", cfg.DType, tile, n)
			}
			// CheckPTX recognizes an initializer's owner. Also check that
			// the owner publishes it before the CTA starts using the barrier.
			_, afterInit, _ := strings.Cut(ptx, "mbarrier.init.")
			beforeArrive, _, found := strings.Cut(afterInit, "mbarrier.arrive.")
			if !found || !strings.Contains(beforeArrive, "@%p_init fence.mbarrier_init.release.cluster;\n    bar.sync 0;") {
				t.Errorf("config %s, tile %v: missing release fence and CTA rendezvous between init and arrive", cfg.DType, tile)
			}
			for _, f := range checkPTXHazards(t, ptx) {
				if f.Rule == "mbarrier-init" {
					t.Errorf("config %s, tile %v: %s at %s:%d", cfg.DType, tile, f.Rule, f.Function, f.Line)
				}
			}
			for _, token := range []string{
				".version 8.8",
				".target sm_103a",
				".address_size 64",
				"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32",
				"tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale",
				"tcgen05.mma.cta_group::1.kind::f16",
				"tcgen05.ld.sync.aligned.32x32b.x8.b32",
				"tcgen05.wait::ld.sync.aligned",
				"tcgen05.dealloc.cta_group::1.sync.aligned.b32",
				"cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes",
			} {
				if !strings.Contains(ptx, token) {
					t.Errorf("EmitAfmoeTCGen05PTX missing %q in output:\n%s", token, ptx)
				}
			}
		}
	}

	if _, err := EmitAfmoeTCGen05PTX(nil, 64, 64, 32); err == nil {
		t.Error("expected error for nil afmoeConfig")
	}
	if _, err := EmitAfmoeTCGen05PTX(NewTrinityMiniConfig(), 64, 64, 16); err == nil {
		t.Error("expected error for tileK=16 (not a multiple of 32)")
	}

	// 3. If nvcc is available on PATH, verify afmoe_tcgen05.cu compiles cleanly.
	if nvcc, err := exec.LookPath("nvcc"); err == nil {
		dir := t.TempDir()
		cuPath := filepath.Join(dir, "afmoe_tcgen05.cu")
		ptxPath := filepath.Join(dir, "afmoe_tcgen05.ptx")
		if err := os.WriteFile(cuPath, []byte(cuSrc), 0o644); err != nil {
			t.Fatal(err)
		}
		var stderr bytes.Buffer
		cmd := exec.CommandContext(t.Context(), nvcc, "-arch=sm_80", "-ptx", "-o", ptxPath, cuPath)
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			t.Fatalf("nvcc -arch=sm_80 -ptx failed: %v\n%s", err, stderr.String())
		}
	}
}

func TestAfmoeTCGen05MXFP8GEMMAndGroupedMoE(t *testing.T) {
	rng := rand.New(rand.NewPCG(103, 2026))
	randF32 := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = afmoeBF16(float32(rng.NormFloat64()) * scale)
		}
		return out
	}

	// 1. Verify SimulateTCGen05MXFP8GEMM against afmoeLinearMXFP8Host across multiple tile shapes.
	for _, tc := range []struct {
		name                string
		m, n, k             int
		tileM, tileN, tileK int
	}{
		{"M16_N16_K64_Tile16x16x32", 16, 16, 64, 16, 16, 32},
		{"M32_N48_K96_Tile16x16x32", 32, 48, 96, 16, 16, 32},
		{"M20_N36_K64_TailBounds_Tile32x32x32", 20, 36, 64, 32, 32, 32},
		{"M64_N64_K128_Tile64x64x64", 64, 64, 128, 64, 64, 64},
	} {
		t.Run("GEMM_"+tc.name, func(t *testing.T) {
			aF32 := randF32(tc.m*tc.k, 0.5)
			bF32 := randF32(tc.n*tc.k, 0.25)
			aE4M3, aScale := QuantizeF32ToMXFP8(aF32)
			bE4M3, bScale := QuantizeF32ToMXFP8(bF32)

			idesc, err := EncodeTCGen05Idesc64(TCGen05InstructionDescriptor{
				Kind:           TCGen05MMAKindMXF8F6F4BlockSc,
				TileM:          tc.tileM,
				TileN:          tc.tileN,
				TileK:          tc.tileK,
				AccumFP32:      true,
				BlockScaleSize: 32,
				TMEMAccumCol:   0,
				TMEMScaleACol:  uint32(tc.tileN),
				TMEMScaleBCol:  uint32(tc.tileN + 32),
			})
			if err != nil {
				t.Fatalf("EncodeTCGen05Idesc64: %v", err)
			}

			want, err := afmoeLinearMXFP8Host(aE4M3, aScale, bE4M3, bScale, tc.m, tc.n, tc.k, true)
			if err != nil {
				t.Fatalf("afmoeLinearMXFP8Host: %v", err)
			}
			got, stats, err := SimulateTCGen05MXFP8GEMM(aE4M3, aScale, bE4M3, bScale, tc.m, tc.n, tc.k, idesc, true)
			if err != nil {
				t.Fatalf("SimulateTCGen05MXFP8GEMM: %v", err)
			}
			if stats.TMEMTotalCols < 32 || stats.TMEMTotalCols > 512 {
				t.Errorf("TMEMTotalCols = %d outside [32, 512]", stats.TMEMTotalCols)
			}
			if stats.SwizzledTilesA == 0 || stats.SwizzledTilesB == 0 {
				t.Errorf("expected non-zero swizzled tile counts: %+v", stats)
			}
			diff, scale := maxAbsDiff(got, want)
			if diff > 1e-6*scale {
				t.Fatalf("SimulateTCGen05MXFP8GEMM mismatch: maxDiff=%g scale=%g", diff, scale)
			}
		})
	}

	// 2. Verify SimulateTCGen05GroupedMoESwiGLU against SimulateGroupedMoEGEMM across parameterized configs.
	for _, tc := range []struct {
		name         string
		tokens       int
		hidden       int
		intermediate int
		numExperts   int
		topK         int
		tileM, tileN int
	}{
		{"Decode_M1_H64_I32_E8_K2", 1, 64, 32, 8, 2, 16, 16},
		{"Verify_M8_H64_I64_E16_K4", 8, 64, 64, 16, 4, 16, 16},
		{"Prefill_M16_H128_I64_E16_K4", 16, 128, 64, 16, 4, 32, 32},
	} {
		t.Run("GroupedMoE_"+tc.name, func(t *testing.T) {
			x := randF32(tc.tokens*tc.hidden, 0.4)
			gateE4M3 := make([][]uint8, tc.numExperts)
			gateScale := make([][]uint8, tc.numExperts)
			upE4M3 := make([][]uint8, tc.numExperts)
			upScale := make([][]uint8, tc.numExperts)
			downE4M3 := make([][]uint8, tc.numExperts)
			downScale := make([][]uint8, tc.numExperts)

			for e := range tc.numExperts {
				gateE4M3[e], gateScale[e] = QuantizeF32ToMXFP8(randF32(tc.intermediate*tc.hidden, 0.2))
				upE4M3[e], upScale[e] = QuantizeF32ToMXFP8(randF32(tc.intermediate*tc.hidden, 0.2))
				downE4M3[e], downScale[e] = QuantizeF32ToMXFP8(randF32(tc.hidden*tc.intermediate, 0.2))
			}

			totalRoutes := tc.tokens * tc.topK
			routeExpert := make([]int, totalRoutes)
			for tok := range tc.tokens {
				for k := range tc.topK {
					routeExpert[tok*tc.topK+k] = (tok*3 + k*5) % tc.numExperts
				}
			}
			expertOffsets := make([]int32, tc.numExperts+1)
			sortedSlots := make([]int32, totalRoutes)
			cursor := int32(0)
			for e := range tc.numExperts {
				expertOffsets[e] = cursor
				for r, expID := range routeExpert {
					if expID == e {
						sortedSlots[cursor] = int32(r)
						cursor++
					}
				}
			}
			expertOffsets[tc.numExperts] = cursor

			idescGU, err := EncodeTCGen05Idesc64(TCGen05InstructionDescriptor{
				Kind:           TCGen05MMAKindMXF8F6F4BlockSc,
				TileM:          tc.tileM,
				TileN:          tc.tileN,
				TileK:          32,
				AccumFP32:      true,
				BlockScaleSize: 32,
				TMEMScaleACol:  uint32(tc.tileN),
				TMEMScaleBCol:  uint32(tc.tileN + 32),
			})
			if err != nil {
				t.Fatal(err)
			}
			idescDown, err := EncodeTCGen05Idesc64(TCGen05InstructionDescriptor{
				Kind:           TCGen05MMAKindMXF8F6F4BlockSc,
				TileM:          tc.tileM,
				TileN:          tc.tileN,
				TileK:          32,
				AccumFP32:      true,
				BlockScaleSize: 32,
				TMEMScaleACol:  uint32(tc.tileN),
				TMEMScaleBCol:  uint32(tc.tileN + 32),
			})
			if err != nil {
				t.Fatal(err)
			}

			wantAct, wantOut, err := SimulateGroupedMoEGEMM(
				x,
				gateE4M3, gateScale, upE4M3, upScale, downE4M3, downScale,
				expertOffsets, sortedSlots,
				tc.hidden, tc.intermediate, tc.numExperts, tc.topK,
				0,
			)
			if err != nil {
				t.Fatalf("SimulateGroupedMoEGEMM: %v", err)
			}

			gotAct, gotOut, stats, err := SimulateTCGen05GroupedMoESwiGLU(
				x,
				gateE4M3, gateScale, upE4M3, upScale, downE4M3, downScale,
				expertOffsets, sortedSlots,
				tc.hidden, tc.intermediate, tc.numExperts, tc.topK,
				idescGU, idescDown,
				0,
			)
			if err != nil {
				t.Fatalf("SimulateTCGen05GroupedMoESwiGLU: %v", err)
			}
			if stats.ActiveExperts == 0 || stats.TotalRoutes != totalRoutes {
				t.Errorf("unexpected stats: %+v", stats)
			}
			if diff, scale := maxAbsDiff(gotAct, wantAct); diff > 1e-6*scale {
				t.Fatalf("SwiGLU activation mismatch: diff=%g scale=%g", diff, scale)
			}
			if diff, scale := maxAbsDiff(gotOut, wantOut); diff > 1e-6*scale {
				t.Fatalf("Down projection output mismatch: diff=%g scale=%g", diff, scale)
			}

			// Verify non-zero fault flag (`if (*d_fault != 0) return;`) aborts writing output.
			_, faultOut, _, err := SimulateTCGen05GroupedMoESwiGLU(
				x,
				gateE4M3, gateScale, upE4M3, upScale, downE4M3, downScale,
				expertOffsets, sortedSlots,
				tc.hidden, tc.intermediate, tc.numExperts, tc.topK,
				idescGU, idescDown,
				1,
			)
			if err != nil {
				t.Fatalf("SimulateTCGen05GroupedMoESwiGLU fault test: %v", err)
			}
			for i, v := range faultOut {
				if v != 0 {
					t.Fatalf("expected zero output when faultFlag=1, got %g at index %d", v, i)
				}
			}
		})
	}
}
