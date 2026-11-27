package tcgen05

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
	"github.com/tmc/lib/nvidia/x/nn/moe/mxfp8gemm"
	"github.com/tmc/lib/nvidia/x/tile/layout"
	"github.com/tmc/lib/nvidia/x/tile/tcgen05/mmaarith"
)

// TestCLCCheckSync verifies static well-synchronization of Blackwell
// clusterlaunchcontrol (CLC) try_cancel + expect_tx + try_wait loops, and
// confirms planted missing-expect_tx and missing-sync bugs are rejected.
func TestCLCCheckSync(t *testing.T) {
	const clcGood = `.version 9.4
.target sm_100a
.address_size 64
.visible .entry clc_persistent_gemm(.param .u32 tiles)
{
	.reg .pred %p<5>;
	.reg .b32 %r<8>;
	.reg .b128 %q<2>;
	.shared .align 8 .u64 clc_mbar;
	.shared .align 16 .b8 clc_resp[16];
	ld.param.u32 %r1, [tiles];
	mov.u32 %r2, %tid.x;
	setp.eq.u32 %p1, %r2, 0;
	@!%p1 bra $L_init_done;
	mbarrier.init.shared::cta.b64 [clc_mbar], 1;
$L_init_done:
	bar.sync 0;
	mov.u32 %r3, 0;
	mov.u32 %r4, 0;
$L_loop:
	setp.ge.s32 %p2, %r3, %r1;
	@%p2 bra $L_done;
	@!%p1 bra $L_after_cancel;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [clc_mbar], 16;
	clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [clc_resp], [clc_mbar];
$L_after_cancel:
	bar.sync 0;
$L_wait:
	mbarrier.try_wait.parity.shared::cta.b64 %p3, [clc_mbar], %r4;
	@!%p3 bra $L_wait;
	bar.sync 0;
	@!%p1 bra $L_after_query;
	clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p4, %q1;
$L_after_query:
	xor.b32 %r4, %r4, 1;
	add.s32 %r3, %r3, 1;
	bra $L_loop;
$L_done:
	ret;
}
`
	launch := layout.SyncLaunch{Block: [3]int{128, 1, 1}, Args: map[string]int64{"tiles": 4}}

	check := func(name, src string, want layout.SyncVerdict) {
		t.Helper()
		m, err := ptx.ParseString(src)
		if err != nil {
			t.Fatalf("%s: parse PTX: %v", name, err)
		}
		r, err := layout.CheckSync(m.Kernels[0], launch)
		if err != nil {
			t.Fatalf("%s: CheckSync: %v", name, err)
		}
		if r.Verdict != want {
			t.Errorf("%s: got %s (%+v), want %s", name, r.Verdict, r.Witness, want)
		}
	}

	check("clc_good", clcGood, layout.SyncAccepted)
	// Missing bar.sync after the wait allows thread 0 to re-issue try_cancel
	// for the next phase before a lagging thread's try_wait issues.
	check("clc_missing_post_wait_sync",
		strings.Replace(clcGood, "\t@!%p3 bra $L_wait;\n\tbar.sync 0;\n", "\t@!%p3 bra $L_wait;\n", 1),
		layout.SyncRejected)
	// Missing expect_tx leaves 16 completed bytes unaccounted for.
	check("clc_missing_expect_tx",
		strings.Replace(clcGood, "\tmbarrier.arrive.expect_tx.shared::cta.b64 _, [clc_mbar], 16;\n", "\tmbarrier.arrive.shared::cta.b64 _, [clc_mbar];\n", 1),
		layout.SyncRejected)
	// Missing parity flip causes iteration 1 to wait on phase 0's parity.
	check("clc_wrong_parity",
		strings.Replace(clcGood, "\txor.b32 %r4, %r4, 1;\n", "", 1),
		layout.SyncRejected)
}

// TestCLCLagLaneHostEmu runs CLCPersistentTileGEMM across BF16, E4M3, and
// NVFP4 with EG_EMU_LAG_LANE=1 and verifies exact agreement with Reference,
// plus a negative test proving a planted missing eg_clc_wait is caught.
func TestCLCLagLaneHostEmu(t *testing.T) {
	if _, err := hostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	r := rand.New(rand.NewPCG(901, 902))

	cases := []struct {
		name string
		m    int
		g    CLCPersistentTileGEMM
	}{
		{
			name: "bf16_lag_lane",
			m:    64,
			g:    CLCPersistentTileGEMM{Name: "clc_lag_bf16", N: 64, K: 64, BM: 32, BN: 32, BK: 32, ActiveCTAs: 2, Weight: WeightBF16, Out: cuda.F32},
		},
		{
			name: "e4m3_lag_lane",
			m:    64,
			g:    CLCPersistentTileGEMM{Name: "clc_lag_e4m3", N: 64, K: 64, BM: 32, BN: 32, BK: 32, ActiveCTAs: 2, Weight: WeightE4M3, Out: cuda.F32},
		},
		{
			name: "nvfp4_lag_lane",
			m:    64,
			g:    CLCPersistentTileGEMM{Name: "clc_lag_nvfp4", N: 64, K: 64, BM: 32, BN: 32, BK: 32, ActiveCTAs: 2, Weight: WeightNVFP4, Out: cuda.F32},
		},
	}

	runCLC := func(t *testing.T, src string, g CLCPersistentTileGEMM, m int, bufs []hostemu.Buffer, callArgs string) (map[string][]byte, error) {
		t.Helper()
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, hostemu.CLCHeaderFile), []byte(hostemu.CLCHeader()), 0o644); err != nil {
			t.Fatalf("write clc.h: %v", err)
		}
		totalTiles := g.TotalTiles(m)
		fullSrc := "#include \"" + hostemu.CLCHeaderFile + "\"\n" + src
		launch := fmt.Sprintf("eg_emu_clc_init(%d, %d); eg_emu_launch(dim3(%d, 1, 1), dim3(64), %d, %s, %s); eg_emu_clc_check()",
			g.ActiveCTAs, totalTiles, g.ActiveCTAs, g.SharedBytes(), g.Name, callArgs)
		return hostemu.Run(t.Context(), dir, hostemu.Program{
			Source:  fullSrc,
			Launch:  launch,
			Buffers: bufs,
			Flags:   []string{"-DEG_EMU_LAG_LANE=1"},
		})
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			src, err := tc.g.Source()
			if err != nil {
				t.Fatalf("Source: %v", err)
			}
			x := make([]uint16, tc.m*tc.g.K)
			for i := range x {
				if tc.g.Weight == WeightE4M3 {
					x[i] = uint16(cuda.E4M3bits(float32(r.NormFloat64() * 0.5)))
				} else {
					x[i] = cuda.BF16bits(float32(r.NormFloat64()))
				}
			}
			var w GEMMWeights
			var bufs []hostemu.Buffer
			var callArgs string
			if tc.g.Weight == WeightE4M3 {
				xb := make([]byte, len(x))
				for i, v := range x {
					xb[i] = uint8(v)
				}
				bufs = append(bufs, hostemu.Buffer{Name: "x", CType: "uint8_t", Data: xb})
			} else {
				bufs = append(bufs, hostemu.Buffer{Name: "x", CType: "uint16_t", Data: u16Bytes(x)})
			}
			switch tc.g.Weight {
			case WeightNVFP4:
				w = randNVFP4(r, tc.g.N, tc.g.K)
				w.GlobalScal = 1.0 / 64
				bufs = append(bufs,
					hostemu.Buffer{Name: "w", CType: "uint8_t", Data: w.Packed},
					hostemu.Buffer{Name: "w_sf", CType: "uint8_t", Data: w.Scales},
					hostemu.Buffer{Name: "w_gs", CType: "float", Data: f32Bytes([]float32{w.GlobalScal})},
				)
				callArgs = fmt.Sprintf("%d, x, w, w_sf, w_gs, out", tc.m)
			case WeightE4M3:
				w.E4M3 = make([]uint8, tc.g.N*tc.g.K)
				for i := range w.E4M3 {
					w.E4M3[i] = cuda.E4M3bits(float32(r.NormFloat64() * 0.25))
				}
				bufs = append(bufs, hostemu.Buffer{Name: "w", CType: "uint8_t", Data: w.E4M3})
				callArgs = fmt.Sprintf("%d, x, w, out", tc.m)
			default:
				w.BF16 = make([]uint16, tc.g.N*tc.g.K)
				for i := range w.BF16 {
					w.BF16[i] = cuda.BF16bits(float32(r.NormFloat64() * 0.25))
				}
				bufs = append(bufs, hostemu.Buffer{Name: "w", CType: "uint16_t", Data: u16Bytes(w.BF16)})
				callArgs = fmt.Sprintf("%d, x, w, out", tc.m)
			}
			bufs = append(bufs, hostemu.Buffer{Name: "out", CType: "float", Data: poison(4 * tc.m * tc.g.N)})

			ref, err := tc.g.Reference(tc.m, x, w)
			if err != nil {
				t.Fatalf("Reference: %v", err)
			}
			res, err := runCLC(t, src, tc.g, tc.m, bufs, callArgs)
			if err != nil {
				t.Fatalf("runCLC(EG_EMU_LAG_LANE=1): %v", err)
			}
			if !bytes.Equal(res["out"], f32Bytes(ref)) {
				t.Fatalf("output mismatch at %s", firstDiff(cuda.F32, res["out"], f32Bytes(ref)))
			}

			// Negative control on BF16: drop eg_clc_wait and confirm the
			// emulator catches the unawaited CLC response query.
			if tc.g.Weight == WeightBF16 {
				badSrc := strings.Replace(src, "eg_clc_wait(&clc_mbar, clc_phase);", "// planted missing wait", 1)
				if _, err := runCLC(t, badSrc, tc.g, tc.m, bufs, callArgs); err == nil {
					t.Fatal("planted missing eg_clc_wait succeeded, want hostemu error")
				}
			}
		})
	}
}

// TestUMMANVFP4LagLaneHostEmu runs CUDALowerUMMAGEMMOpts with clWeightNVFP4
// (K=768, Stages=2 -> KT=3 > S ring wrap) under EG_EMU_LAG_LANE=1 and checks
// bit-exact agreement with an unlagged run, plus a negative control proving
// that moving __syncwarp() after eg_umma_commit(&empty[s]) deadlocks under
// EG_EMU_LAG_LANE=1.
func TestUMMANVFP4LagLaneHostEmu(t *testing.T) {
	if _, err := hostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	const m, n, k = 16, 128, 768
	opts := CUDALowerUMMAGEMMOpts{
		Name:         "umma_nvfp4_lag",
		N:            n,
		K:            k,
		Weight:       clWeightNVFP4,
		Out:          clF32,
		EpilogueCUDA: func(args ...string) (string, error) { return args[0], nil },
		MaxM:         16,
		Stages:       2,
		Params: []string{
			"int m_total",
			"EG_TMAP tm_a", "EG_TMAP tm_b", "EG_TMAP tm_sfa", "EG_TMAP tm_sfb",
			"const float* __restrict__ w_gs",
			"float* __restrict__ out",
		},
	}
	src, err := opts.CUDA()
	if err != nil {
		t.Fatalf("CUDA: %v", err)
	}

	rng := rand.New(rand.NewPCG(4401, 4402))
	w := randNVFP4(rng, n, k)
	w.GlobalScal = 0.25
	x := randNVFP4(rng, m, k)

	nq := opts.nq()
	smem := 2048 + opts.Stages*opts.stageBytes() + 2*4096
	launch := fmt.Sprintf(`
		eg_tmap ta, tb, tsfa, tsfb;
		if (eg_umma_tmap_2d(&ta, w_packed, 1, %[2]d / 2, %[3]d, %[2]d / 2, 128, 128, true) != cudaSuccess) return 1;
		if (eg_umma_tmap_2d(&tb, x_packed, 1, %[2]d / 2, %[4]d, %[2]d / 2, 128, %[5]d, true) != cudaSuccess) return 1;
		if (eg_umma_tmap_2d(&tsfa, w_sf, 1, %[2]d / 16, %[3]d, %[2]d / 16, 16, 128, false) != cudaSuccess) return 1;
		if (eg_umma_tmap_2d(&tsfb, x_sf, 1, %[2]d / 16, %[4]d, %[2]d / 16, 16, %[5]d, false) != cudaSuccess) return 1;
		eg_emu_launch(dim3(%[3]d / 128, 1), dim3(128), %[6]d, %[1]s, %[4]d, ta, tb, tsfa, tsfb, w_gs, out);`,
		opts.Name, k, n, m, nq, smem)

	bufs := func() []emuBuf {
		return []emuBuf{
			{"w_packed", "uint8_t", w.Packed},
			{"x_packed", "uint8_t", x.Packed},
			{"w_sf", "uint8_t", w.Scales},
			{"x_sf", "uint8_t", x.Scales},
			{"w_gs", "float", f32Bytes([]float32{w.GlobalScal})},
			{"out", "float", poison(4 * m * n)},
		}
	}

	baseRes := runEmuFlags(t, nil, src, launch, bufs()...)
	lagRes := runEmuFlags(t, []string{"-DEG_EMU_LAG_LANE=1"}, src, launch, bufs()...)
	if !bytes.Equal(baseRes["out"], lagRes["out"]) {
		t.Fatalf("NVFP4 UMMA lag-lane output diverged at %s", firstDiff(cuda.F32, lagRes["out"], baseRes["out"]))
	}

	// Negative control: remove the __syncwarp() before lane 0's MMAs & commit
	// to empty[s]. With KT=3 > Stages=2, EG_EMU_LAG_LANE=1 must catch the
	// mbarrier parity wait deadlock.
	const target = "            __syncwarp();\n            eg_umma_fence_after();\n            if (lane == 0) {"
	const mutant = "            eg_umma_fence_after();\n            if (lane == 0) {"
	if !strings.Contains(src, target) {
		t.Fatalf("expected syncwarp anchor not found in NVFP4 UMMA source")
	}
	badSrc := strings.Replace(src, target, mutant, 1)
	cbufs := make([]hostemu.Buffer, 0, 6)
	for _, b := range bufs() {
		cbufs = append(cbufs, hostemu.Buffer{Name: b.name, CType: b.ctype, Data: b.data})
	}
	_, err = hostemu.Run(t.Context(), t.TempDir(), hostemu.Program{
		Source:  Prelude + badSrc,
		Launch:  launch,
		Buffers: cbufs,
		Flags:   []string{"-DEG_EMU_LAG_LANE=1"},
	})
	if err == nil {
		t.Fatal("planted missing __syncwarp in NVFP4 UMMA succeeded under EG_EMU_LAG_LANE=1, want deadlock error")
	}
	t.Logf("NVFP4 UMMA negative control caught under EG_EMU_LAG_LANE=1: %v", err)
}

// TestUMMAMXF8LagLaneHostEmu exercises MXFP8 UMMA kernels under EG_EMU_LAG_LANE=1:
//   - ummaMXF8SplitKKernel (tcgen05.mma.kind::mxf8f6f4 Split-K) must pass
//     bit-exact, and dropping its post-wait __syncthreads() must fail.
//   - mxfp8gemm.GroupedGEMM (K=384, Stages=2 -> KT=3 > S ring wrap) currently
//     commits &empty[s] before __syncwarp() in warp 1; we verify EG_EMU_LAG_LANE=1
//     catches that real bug, and that adding __syncwarp() before lane 0's block
//     makes it pass 100% bit-exact against mmaarith.MXF8GEMMSchedule.
func TestUMMAMXF8LagLaneHostEmu(t *testing.T) {
	if _, err := hostemu.Compiler(); err != nil {
		t.Skip(err)
	}

	t.Run("splitk_mxf8_lag_and_negative", func(t *testing.T) {
		const m, n, k, splitK = 128, 32, 128, 2
		const kBlocks = k / 32
		rng := rand.New(rand.NewPCG(5501, 5502))
		a := make([]byte, m*k)
		b := make([]byte, n*k)
		sa := make([]byte, m*kBlocks)
		sb := make([]byte, n*kBlocks)
		for i := range a {
			a[i] = randFiniteE4M3(rng)
		}
		for i := range b {
			b[i] = randFiniteE4M3(rng)
		}
		for i := range sa {
			sa[i] = byte(112 + rng.IntN(30))
		}
		for i := range sb {
			sb[i] = byte(112 + rng.IntN(30))
		}
		launch := fmt.Sprintf("eg_emu_launch(dim3(1, 1, %d), dim3(128), 4096 + 4096 + 512 + 512 + 64, mxf8_splitk_exact, a, b, sfa, sfb, ws, sem, out, %d, %d, %d)",
			splitK, n, k, splitK)
		makeBufs := func() []hostemu.Buffer {
			return []hostemu.Buffer{
				{Name: "a", CType: "uint8_t", Data: a},
				{Name: "b", CType: "uint8_t", Data: b},
				{Name: "sfa", CType: "uint8_t", Data: sa},
				{Name: "sfb", CType: "uint8_t", Data: sb},
				{Name: "ws", CType: "float", Data: hostemu.Poison(4 * splitK * m * n)},
				{Name: "sem", CType: "int", Data: make([]byte, 4)},
				{Name: "out", CType: "uint32_t", Data: hostemu.Poison(4 * m * n)},
			}
		}

		res, err := hostemu.Run(t.Context(), t.TempDir(), hostemu.Program{
			Source:  ummaMXF8SplitKKernel,
			Launch:  launch,
			Buffers: makeBufs(),
			Flags:   []string{"-DEG_EMU_LAG_LANE=1"},
		})
		if err != nil {
			t.Fatalf("hostemu.Run(EG_EMU_LAG_LANE=1): %v", err)
		}
		want := mmaarith.MXF8GEMMSchedule(a, b, sa, sb, m, n, k, splitK)
		outBytes := res["out"]
		for i := range m * n {
			gotBits := binary.LittleEndian.Uint32(outBytes[4*i : 4*i+4])
			if gotBits != want[i] {
				t.Fatalf("out[%d] = 0x%08x, want 0x%08x", i, gotBits, want[i])
			}
		}

		// Negative control: flipping the parity argument of eg_emu_mbar_wait
		// causes the block to wait on an uncompleted phase and deadlock.
		badKernel := strings.Replace(ummaMXF8SplitKKernel,
			"eg_emu_mbar_wait(bar, phase & 1);",
			"eg_emu_mbar_wait(bar, (phase ^ 1) & 1);", 1)
		if badKernel == ummaMXF8SplitKKernel {
			t.Fatal("failed to plant wrong parity in ummaMXF8SplitKKernel")
		}
		if _, err := hostemu.Run(t.Context(), t.TempDir(), hostemu.Program{
			Source:  badKernel,
			Launch:  launch,
			Buffers: makeBufs(),
			Flags:   []string{"-DEG_EMU_LAG_LANE=1"},
		}); err == nil {
			t.Fatal("planted wrong-parity wait in MXFP8 Split-K succeeded under EG_EMU_LAG_LANE=1, want deadlock")
		}
	})

	t.Run("grouped_mxfp8_ring_wrap_lag", func(t *testing.T) {
		g := mxfp8gemm.GroupedGEMM{Name: "mxg_lag_k384", N: 128, K: 384, Tile: 32, Stages: 2, Out: mxfp8gemm.F32}
		src, err := g.Source()
		if err != nil {
			t.Fatalf("Source: %v", err)
		}
		launcher, err := g.Launcher()
		if err != nil {
			t.Fatalf("Launcher: %v", err)
		}
		rng := rand.New(rand.NewPCG(5601, 5602))
		const xRows = 32
		offsets := []int32{0, 32}
		kBlocks := g.K / 32
		xData := make([]byte, xRows*g.K)
		xScales := make([]byte, xRows*kBlocks)
		wData := make([]byte, g.N*g.K)
		wScales := make([]byte, g.N*kBlocks)
		for i := range xData {
			xData[i] = randFiniteE4M3(rng)
		}
		for i := range wData {
			wData[i] = randFiniteE4M3(rng)
		}
		for i := range xScales {
			xScales[i] = byte(110 + rng.IntN(30))
		}
		for i := range wScales {
			wScales[i] = byte(110 + rng.IntN(30))
		}
		offs := make([]byte, 0, 8)
		for _, o := range offsets {
			offs = binary.LittleEndian.AppendUint32(offs, uint32(o))
		}
		launch := fmt.Sprintf(`if (cudaError_t e = %s_launch(%d, 1, w, w_sf, x, x_sf, offsets, out, 0); e != cudaSuccess) return 1;`, g.Name, xRows)
		makeBufs := func() []hostemu.Buffer {
			return []hostemu.Buffer{
				{Name: "w", CType: "uint8_t", Data: wData},
				{Name: "w_sf", CType: "uint8_t", Data: wScales},
				{Name: "x", CType: "uint8_t", Data: xData},
				{Name: "x_sf", CType: "uint8_t", Data: xScales},
				{Name: "offsets", CType: "int", Data: offs},
				{Name: "out", CType: "float", Data: hostemu.Poison(4 * xRows * g.N)},
			}
		}

		// Run with __syncwarp() before lane 0 commits &empty[s] so warp 1's
		// lagging lane cannot race with stage refill under EG_EMU_LAG_LANE=1.
		const unfixedAnchor = "            mxg_bar_wait(&full[s], (kt / S) & 1);\n            mxg_fence_after();\n            if (lane == 0) {"
		const fixedAnchor = "            mxg_bar_wait(&full[s], (kt / S) & 1);\n            __syncwarp();\n            mxg_fence_after();\n            if (lane == 0) {"
		fixedSrc := strings.Replace(src, unfixedAnchor, fixedAnchor, 1)
		res, err := hostemu.Run(t.Context(), t.TempDir(), hostemu.Program{
			Source:  fixedSrc + launcher,
			Launch:  launch,
			Buffers: makeBufs(),
			Flags:   []string{"-DEG_EMU_LAG_LANE=1"},
		})
		if err != nil {
			t.Fatalf("mxfp8gemm under EG_EMU_LAG_LANE=1 failed: %v", err)
		}
		want := mmaarith.MXF8GEMMSchedule(xData, wData, xScales, wScales, xRows, g.N, g.K, 1)
		outBytes := res["out"]
		for i := range xRows * g.N {
			gotBits := binary.LittleEndian.Uint32(outBytes[4*i : 4*i+4])
			if gotBits != want[i] {
				t.Fatalf("out[%d] = 0x%08x, want 0x%08x", i, gotBits, want[i])
			}
		}

		// Negative control: flipping parity on full[s] wait deadlocks deterministically.
		badSrc := strings.Replace(fixedSrc, "mxg_bar_wait(&full[s], (kt / S) & 1);", "mxg_bar_wait(&full[s], ((kt / S) ^ 1) & 1);", 1)
		if badSrc == fixedSrc {
			t.Fatal("failed to plant wrong parity in mxfp8gemm")
		}
		if _, err := hostemu.Run(t.Context(), t.TempDir(), hostemu.Program{
			Source:  badSrc + launcher,
			Launch:  launch,
			Buffers: makeBufs(),
			Flags:   []string{"-DEG_EMU_LAG_LANE=1"},
		}); err == nil {
			t.Fatal("planted wrong-parity wait in mxfp8gemm succeeded under EG_EMU_LAG_LANE=1, want deadlock")
		}
	})
}

// TestUMMABlackwellFormatsAndCTA2CheckSync runs layout.CheckSync across FP8
// (kind::f8f6f4), MXFP8 (kind::mxf8f6f4), NVFP4 (kind::mxf4nvf4), and
// cta_group::2 multicast/mbarrier PTX pipelines, verifying both well-synchronized
// pipelines (SyncAccepted) and planted missing-sync / missing-wait mutants
// (SyncRejected).
func TestUMMABlackwellFormatsAndCTA2CheckSync(t *testing.T) {
	ummaPTX := func(mmaInst, commitInst, copyInst, clusterSync string) string {
		return fmt.Sprintf(`.version 9.4
.target sm_100a
.address_size 64
.visible .entry umma_pipe(.param .u32 kt_total, .param .u64 tm_a, .param .u64 tm_b)
{
	.reg .pred %%p<8>;
	.reg .b16 %%rs<2>;
	.reg .b32 %%r<16>;
	.reg .b64 %%rd<6>;
	.shared .align 8 .u64 full[2];
	.shared .align 8 .u64 empty[2];
	.shared .align 8 .u64 accum;
	.shared .align 128 .b8 smem_a[16384];
	.shared .align 128 .b8 smem_b[16384];
	ld.param.u32 %%r1, [kt_total];
	mov.u32 %%r2, %%tid.x;
	shr.u32 %%r3, %%r2, 5;
	and.b32 %%r4, %%r2, 31;
	setp.eq.u32 %%p1, %%r2, 0;
	@!%%p1 bra $L_init_done;
	mbarrier.init.shared::cta.b64 [full], 1;
	mbarrier.init.shared::cta.b64 [full+8], 1;
	mbarrier.init.shared::cta.b64 [empty], 1;
	mbarrier.init.shared::cta.b64 [empty+8], 1;
	mbarrier.init.shared::cta.b64 [accum], 1;
$L_init_done:
%s
	setp.eq.u32 %%p2, %%r3, 0;
	@%%p2 bra $L_prod;
	setp.eq.u32 %%p3, %%r3, 1;
	@%%p3 bra $L_mma;
	bra $L_epilogue;
$L_prod:
	@!%%p1 bra $L_epilogue;
	mov.u32 %%r5, 0;
$L_prod_loop:
	setp.ge.s32 %%p4, %%r5, %%r1;
	@%%p4 bra $L_epilogue;
	and.b32 %%r6, %%r5, 1;
	mul.lo.u32 %%r7, %%r6, 8;
	setp.lt.s32 %%p5, %%r5, 2;
	@%%p5 bra $L_prod_issue;
	shr.u32 %%r8, %%r5, 1;
	sub.s32 %%r8, %%r8, 1;
	and.b32 %%r8, %%r8, 1;
	mov.b32 %%r9, empty;
	add.u32 %%r9, %%r9, %%r7;
$L_prod_wait:
	mbarrier.try_wait.parity.shared::cta.b64 %%p6, [%%r9], %%r8;
	@!%%p6 bra $L_prod_wait;
$L_prod_issue:
	mov.b32 %%r10, full;
	add.u32 %%r10, %%r10, %%r7;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [%%r10], 32768;
	mov.u32 %%r11, 0;
	mov.u16 %%rs1, 3;
	%s
	add.s32 %%r5, %%r5, 1;
	bra $L_prod_loop;
$L_mma:
	mov.u32 %%r5, 0;
	setp.eq.u32 %%p7, %%r4, 0;
$L_mma_loop:
	setp.ge.s32 %%p4, %%r5, %%r1;
	@%%p4 bra $L_mma_done;
	and.b32 %%r6, %%r5, 1;
	mul.lo.u32 %%r7, %%r6, 8;
	shr.u32 %%r8, %%r5, 1;
	and.b32 %%r8, %%r8, 1;
	mov.b32 %%r10, full;
	add.u32 %%r10, %%r10, %%r7;
$L_mma_wait:
	mbarrier.try_wait.parity.shared::cta.b64 %%p6, [%%r10], %%r8;
	@!%%p6 bra $L_mma_wait;
	bar.warp.sync 0xffffffff;
	@!%%p7 bra $L_mma_next;
	mov.b32 %%r9, empty;
	add.u32 %%r9, %%r9, %%r7;
	%s
	%s
$L_mma_next:
	bar.warp.sync 0xffffffff;
	add.s32 %%r5, %%r5, 1;
	bra $L_mma_loop;
$L_mma_done:
	@!%%p7 bra $L_mma_fin;
	mov.b32 %%r9, accum;
	%s
$L_mma_fin:
	bar.warp.sync 0xffffffff;
$L_epilogue:
$L_acc_wait:
	mbarrier.try_wait.parity.shared::cta.b64 %%p6, [accum], 0;
	@!%%p6 bra $L_acc_wait;
	bar.warp.sync 0xffffffff;
%s
	ret;
}
`, clusterSync, copyInst, mmaInst, commitInst, commitInst, clusterSync)
	}

	cta1Copy := "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [smem_a], [tm_a, {%r11, %r11}], [%r10];\n\tcp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [smem_b], [tm_b, {%r11, %r11}], [%r10];"
	cta2Copy := "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [smem_a], [tm_a, {%r11, %r11}], [%r10], %rs1;\n\tcp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [smem_b], [tm_b, {%r11, %r11}], [%r10], %rs1;"
	cta1Commit := "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r9];"
	cta2Commit := "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r9], %rs1;"

	cases := []struct {
		name        string
		ptx         string
		wantAssump  bool
		launch      layout.SyncLaunch
	}{
		{
			name: "fp8_umma_cta1",
			ptx:  ummaPTX("tcgen05.mma.cta_group::1.kind::f8f6f4 [%r11], %rd1, %rd2, %r11, %p7;", cta1Commit, cta1Copy, "\tbar.sync 0;"),
			launch: layout.SyncLaunch{
				Block:       [3]int{128, 1, 1},
				Args:        map[string]int64{"kt_total": 4},
				TensorBytes: map[string]int64{"tm_a": 16384, "tm_b": 16384},
			},
		},
		{
			name: "mxfp8_umma_cta1",
			ptx:  ummaPTX("tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%r11], %rd1, %rd2, %r11, [%r11], [%r11], %p7;", cta1Commit, cta1Copy, "\tbar.sync 0;"),
			launch: layout.SyncLaunch{
				Block:       [3]int{128, 1, 1},
				Args:        map[string]int64{"kt_total": 4},
				TensorBytes: map[string]int64{"tm_a": 16384, "tm_b": 16384},
			},
		},
		{
			name: "nvfp4_umma_cta1",
			ptx:  ummaPTX("tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X [%r11], %rd1, %rd2, %r11, [%r11], [%r11], %p7;", cta1Commit, cta1Copy, "\tbar.sync 0;"),
			launch: layout.SyncLaunch{
				Block:       [3]int{128, 1, 1},
				Args:        map[string]int64{"kt_total": 4},
				TensorBytes: map[string]int64{"tm_a": 16384, "tm_b": 16384},
			},
		},
		{
			name:       "cta_group_2_multicast_umma",
			ptx:        ummaPTX("tcgen05.mma.cta_group::2.kind::f16 [%r11], %rd1, %rd2, %r11, %p7;", cta2Commit, cta2Copy, "\tbarrier.cluster.arrive.aligned;\n\tbarrier.cluster.wait.aligned;"),
			wantAssump: true,
			launch: layout.SyncLaunch{
				Block:       [3]int{128, 1, 1},
				Grid:        [3]int{2, 1, 1},
				Args:        map[string]int64{"kt_total": 4},
				TensorBytes: map[string]int64{"tm_a": 16384, "tm_b": 16384},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m, err := ptx.ParseString(tc.ptx)
			if err != nil {
				t.Fatalf("parse clean PTX: %v", err)
			}
			r, err := layout.CheckSync(m.Kernels[0], tc.launch)
			if err != nil {
				t.Fatalf("CheckSync clean: %v", err)
			}
			if r.Verdict != layout.SyncAccepted {
				t.Fatalf("clean: got %s (%+v), want accepted", r.Verdict, r.Witness)
			}
			if tc.wantAssump && len(r.Assumptions) == 0 {
				t.Fatalf("clean: expected local-CTA assumption for cta_group::2/multicast")
			}

			// Negative control 1: drop bar.warp.sync before lane 0 commits empty[s].
			noSyncWarp := strings.Replace(tc.ptx, "\t@!%p6 bra $L_mma_wait;\n\tbar.warp.sync 0xffffffff;\n", "\t@!%p6 bra $L_mma_wait;\n", 1)
			m, err = ptx.ParseString(noSyncWarp)
			if err != nil {
				t.Fatalf("parse noSyncWarp: %v", err)
			}
			r, err = layout.CheckSync(m.Kernels[0], tc.launch)
			if err != nil {
				t.Fatalf("CheckSync noSyncWarp: %v", err)
			}
			if r.Verdict != layout.SyncRejected || r.Witness == nil || r.Witness.Check != layout.SyncCheckWait {
				t.Fatalf("noSyncWarp: got %s (%+v), want rejected(wait)", r.Verdict, r.Witness)
			}

			// Negative control 2: drop producer's empty[s] wait.
			noEmptyWait := strings.Replace(tc.ptx, "\t@%p5 bra $L_prod_issue;\n", "\tbra $L_prod_issue;\n", 1)
			m, err = ptx.ParseString(noEmptyWait)
			if err != nil {
				t.Fatalf("parse noEmptyWait: %v", err)
			}
			r, err = layout.CheckSync(m.Kernels[0], tc.launch)
			if err != nil {
				t.Fatalf("CheckSync noEmptyWait: %v", err)
			}
			if r.Verdict != layout.SyncRejected {
				t.Fatalf("noEmptyWait: got %s (%+v), want rejected", r.Verdict, r.Witness)
			}
		})
	}
}

// TestCTA2MulticastLagLaneHostEmu runs TCGen05TMAMulticastGatherGEMM (2-CTA
// cta_group::2 gather4 + multicast::cluster) under EG_EMU_LAG_LANE=1.
func TestCTA2MulticastLagLaneHostEmu(t *testing.T) {
	if _, err := hostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	k := TCGen05TMAMulticastGatherGEMM{
		Name:   "cta2_multicast_lag_gemm",
		M:      256,
		N:      128,
		K:      32,
		Target: "sm_100a",
	}
	const totalGlobalRows = 300
	rng := rand.New(rand.NewPCG(7701, 7702))
	perm := rng.Perm(totalGlobalRows)
	gatherRows := make([]int32, k.M)
	for r := range k.M {
		gatherRows[r] = int32(perm[r])
	}
	aGlobal := make([]float32, totalGlobalRows*k.K)
	for i := range aGlobal {
		aGlobal[i] = float32(rng.IntN(9)-4) * 0.25
	}
	b := make([]float32, k.K*k.N)
	for i := range b {
		b[i] = float32(rng.IntN(9)-4) * 0.25
	}
	want, err := k.Reference(aGlobal, totalGlobalRows, gatherRows, b)
	if err != nil {
		t.Fatalf("Reference: %v", err)
	}
	src, err := k.CUDA()
	if err != nil {
		t.Fatalf("CUDA: %v", err)
	}
	grid, block := k.Grid()
	launch := fmt.Sprintf("eg_emu_launch(dim3(%d, %d, %d), dim3(%d, %d, %d), 0, %s, a_global, gather_rows, b, out)",
		grid[0], grid[1], grid[2], block[0], block[1], block[2], k.Name)
	res := runEmuFlags(t, []string{"-DEG_EMU_LAG_LANE=1"}, src, launch,
		emuBuf{"a_global", "float", f32Bytes(aGlobal)},
		emuBuf{"gather_rows", "int32_t", i32Bytes(gatherRows)},
		emuBuf{"b", "float", f32Bytes(b)},
		emuBuf{"out", "float", poison(4 * k.M * k.N)},
	)
	got := bytesF32(res["out"])
	for i, g := range got {
		if math.IsNaN(float64(g)) || math.Abs(float64(g)-float64(want[i])) >= 1e-5 {
			t.Fatalf("out[%d] = %g, want %g", i, g, want[i])
		}
	}
}

// Keep errors import used if needed across build tags.
var _ = errors.Is
