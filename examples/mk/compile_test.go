package main

import (
	"bytes"
	"math"
	"path/filepath"
	"strings"
	"testing"
)

func TestKernelsCleanRoomAndEntrypoints(t *testing.T) {
	src := KernelsCUSource()
	if len(src) == 0 {
		t.Fatal("KernelsCUSource returned empty string")
	}

	for _, name := range KernelNames() {
		if !strings.Contains(src, name) {
			t.Errorf("kernels.cu missing expected kernel entrypoint %q", name)
		}
	}

	forbidden := []string{
		"af" + "moe",
		"tri" + "nity",
		"lla" + "ma",
		"20" + "6b",
		"dsp" + "ark",
	}
	lowerSrc := strings.ToLower(src)
	for _, word := range forbidden {
		if strings.Contains(lowerSrc, word) {
			t.Errorf("kernels.cu contains non-agnostic identifier %q", word)
		}
	}
}

func TestBuildTMADescriptor2DAnd3D(t *testing.T) {
	desc2D, err := BuildTMADescriptor2D(
		0x1000_0000,
		1,
		2048, 4096,
		2048,
		128, 64,
		Swizzle128B,
		L2Promo128B,
	)
	if err != nil {
		t.Fatalf("BuildTMADescriptor2D unexpected error: %v", err)
	}
	if len(desc2D.Raw) != 128 {
		t.Fatalf("descriptor length = %d, want 128", len(desc2D.Raw))
	}
	if desc2D.GlobalAddr() != 0x1000_0000 {
		t.Errorf("GlobalAddr = 0x%x, want 0x10000000", desc2D.GlobalAddr())
	}
	if desc2D.Rank() != 2 {
		t.Errorf("Rank = %d, want 2", desc2D.Rank())
	}
	if desc2D.Swizzle() != Swizzle128B {
		t.Errorf("Swizzle = %v, want Swizzle128B", desc2D.Swizzle())
	}
	if desc2D.L2Promotion() != L2Promo128B {
		t.Errorf("L2Promotion = %v, want L2Promo128B", desc2D.L2Promotion())
	}
	if got := desc2D.BoxDims(); got != [3]uint32{128, 64, 1} {
		t.Errorf("BoxDims = %v, want [128 64 1]", got)
	}

	desc3D, err := BuildTMADescriptor3D(
		0x2000_0040,
		2,
		64, 128, 8,
		128, 16384,
		32, 32, 2,
		Swizzle64B,
		L2Promo256B,
	)
	if err != nil {
		t.Fatalf("BuildTMADescriptor3D unexpected error: %v", err)
	}
	if desc3D.Rank() != 3 {
		t.Errorf("Rank = %d, want 3", desc3D.Rank())
	}
	if got := desc3D.GlobalDims(); got != [3]uint64{64, 128, 8} {
		t.Errorf("GlobalDims = %v, want [64 128 8]", got)
	}

	// Verify 16-byte global address alignment check.
	if _, err := BuildTMADescriptor2D(0x1000_0008, 1, 128, 128, 128, 64, 64, Swizzle64B, L2PromoNone); err == nil {
		t.Error("expected error for unaligned globalAddr 0x10000008")
	}
	// Verify swizzle width vs inner box byte width check.
	if _, err := BuildTMADescriptor2D(0x1000_0000, 1, 128, 128, 128, 32, 32, Swizzle128B, L2PromoNone); err == nil {
		t.Error("expected error when Swizzle128B used with 32-byte box")
	}
}

func TestPlanAndEmitTCGen05PTX(t *testing.T) {
	plan, err := PlanTCGen05(128, 1024, 512, 64, 128, 32, "sm_103a")
	if err != nil {
		t.Fatalf("PlanTCGen05 error: %v", err)
	}
	if plan.TotalTMEMColumns <= 0 || plan.TotalTMEMColumns > MaxTMEMColumnsPerCTA {
		t.Fatalf("TotalTMEMColumns = %d out of range (0, %d]", plan.TotalTMEMColumns, MaxTMEMColumnsPerCTA)
	}
	if plan.InstDescriptor == 0 {
		t.Fatal("expected non-zero 64-bit InstDescriptor")
	}

	ptx, err := EmitTCGen05PTX(plan)
	if err != nil {
		t.Fatalf("EmitTCGen05PTX error: %v", err)
	}

	requiredSnippets := []string{
		".version 8.8",
		".target sm_103a",
		"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32",
		"cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes",
		"tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale",
		"tcgen05.ld.sync.aligned.32x32b.x8.b32",
		"tcgen05.dealloc.cta_group::1.sync.aligned.b32",
	}
	for _, snip := range requiredSnippets {
		if !strings.Contains(ptx, snip) {
			t.Errorf("emitted PTX missing %q", snip)
		}
	}
}

func TestBuildGroupedMoEScheduleAndExecutionPlan(t *testing.T) {
	counts := []int{0, 5, 0, 18, 3}
	sched, err := BuildGroupedMoESchedule(counts, 128, 256, 16, 64, 148)
	if err != nil {
		t.Fatalf("BuildGroupedMoESchedule error: %v", err)
	}
	if sched.TotalRoutedTokens != 26 {
		t.Errorf("TotalRoutedTokens = %d, want 26", sched.TotalRoutedTokens)
	}
	if sched.ActiveExperts != 3 {
		t.Errorf("ActiveExperts = %d, want 3", sched.ActiveExperts)
	}
	// Expert 1: 1 M-tile * 2 N-tiles = 2
	// Expert 3: 2 M-tiles * 2 N-tiles = 4
	// Expert 4: 1 M-tile * 2 N-tiles = 2 -> total 8 tiles
	if len(sched.Worklist) != 8 {
		t.Errorf("len(Worklist) = %d, want 8", len(sched.Worklist))
	}

	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}

	for _, tc := range []struct {
		m          int
		ep         int
		arch       string
		wantQKV    string
		wantTCGen5 bool
		wantNVLS   bool
	}{
		{m: 1, ep: 1, arch: "sm_103a", wantQKV: "mk_gemv_mxfp8_vec16", wantTCGen5: true, wantNVLS: false},
		{m: 9, ep: 4, arch: "sm_103a", wantQKV: "mk_tcgen05_mxfp8_gemm", wantTCGen5: true, wantNVLS: true},
		{m: 128, ep: 2, arch: "sm_80", wantQKV: "mk_mma_m16n8k16_bf16", wantTCGen5: false, wantNVLS: false},
	} {
		epPlan, err := BuildExecutionPlan(topo, tc.m, tc.ep, tc.arch)
		if err != nil {
			t.Fatalf("BuildExecutionPlan(M=%d, ep=%d, arch=%s): %v", tc.m, tc.ep, tc.arch, err)
		}
		if len(epPlan.StageDispatches) == 0 {
			t.Fatalf("expected non-empty StageDispatches")
		}
		if got := epPlan.StageDispatches[0].KernelName; got != tc.wantQKV {
			t.Errorf("M=%d arch=%s stage[0] kernel = %q, want %q", tc.m, tc.arch, got, tc.wantQKV)
		}
		if epPlan.UsesTCGen05 != tc.wantTCGen5 {
			t.Errorf("M=%d arch=%s UsesTCGen05 = %v, want %v", tc.m, tc.arch, epPlan.UsesTCGen05, tc.wantTCGen5)
		}
		if epPlan.UsesNVLS != tc.wantNVLS {
			t.Errorf("M=%d arch=%s UsesNVLS = %v, want %v", tc.m, tc.arch, epPlan.UsesNVLS, tc.wantNVLS)
		}
	}
}

func TestCPUSimulators(t *testing.T) {
	rows, cols := 4, 16
	w := make([]uint16, rows*cols)
	x := make([]uint16, cols)
	for i := range w {
		w[i] = EncodeBF16(0.25 * float32((i%5)+1))
	}
	for i := range x {
		x[i] = EncodeBF16(0.5)
	}

	y, err := SimulateVec8GEMV(w, x, rows, cols)
	if err != nil {
		t.Fatalf("SimulateVec8GEMV error: %v", err)
	}
	if len(y) != rows {
		t.Fatalf("len(y) = %d, want %d", len(y), rows)
	}
	for r := 0; r < rows; r++ {
		var want float32
		for c := 0; c < cols; c++ {
			want += DecodeBF16(w[r*cols+c]) * DecodeBF16(x[c])
		}
		got := DecodeBF16(y[r])
		if math.Abs(float64(got-want)) > 1e-2 {
			t.Errorf("row %d: got %f, want %f", r, got, want)
		}
	}

	actOut, err := SimulateFusedGateUpSwiGLU(w, w, x, rows, cols)
	if err != nil {
		t.Fatalf("SimulateFusedGateUpSwiGLU error: %v", err)
	}
	for r := 0; r < rows; r++ {
		g := DecodeBF16(y[r])
		silu := g / float32(1.0+math.Exp(float64(-g)))
		want := DecodeBF16(EncodeBF16(silu * g))
		got := DecodeBF16(actOut[r])
		if got != want {
			t.Errorf("SwiGLU row %d: got %f, want %f", r, got, want)
		}
	}

	// Test SimulateGroupedMoEGEMM
	numExperts, nDim, kDim := 2, 8, 16
	sched, err := BuildGroupedMoESchedule([]int{2, 1}, nDim, kDim, 2, 4, 8)
	if err != nil {
		t.Fatalf("BuildGroupedMoESchedule: %v", err)
	}
	tokensIn := make([]uint16, sched.TotalRoutedTokens*kDim)
	for i := range tokensIn {
		tokensIn[i] = EncodeBF16(1.0)
	}
	expWeights := make([]uint16, numExperts*nDim*kDim)
	for e := 0; e < numExperts; e++ {
		for idx := 0; idx < nDim*kDim; idx++ {
			expWeights[e*nDim*kDim+idx] = EncodeBF16(float32(e + 1))
		}
	}
	routing := []float32{0.5, 1.0, 0.25}

	moeOut, err := SimulateGroupedMoEGEMM(tokensIn, expWeights, routing, sched, numExperts, nDim, kDim)
	if err != nil {
		t.Fatalf("SimulateGroupedMoEGEMM: %v", err)
	}
	// Token 0 (expert 0, weight=1.0, kDim=16, routing=0.5) => 16 * 1.0 * 0.5 = 8.0
	if got := DecodeBF16(moeOut[0]); got != 8.0 {
		t.Errorf("moeOut[0] = %f, want 8.0", got)
	}
	// Token 2 (expert 1, weight=2.0, kDim=16, routing=0.25) => 16 * 2.0 * 0.25 = 8.0
	if got := DecodeBF16(moeOut[2*nDim]); got != 8.0 {
		t.Errorf("moeOut[2*nDim] = %f, want 8.0", got)
	}
}

func TestPlanAndCompileCLISubcommands(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if err := runPlanCmd([]string{"-preset", "small", "-m", "9", "-ep", "2", "-arch", "sm_103a"}, &stdout, &stderr); err != nil {
		t.Fatalf("runPlanCmd failed: %v (stderr: %s)", err, stderr.String())
	}
	planOut := stdout.String()
	for _, want := range []string{
		"Execution Plan (arch=sm_103a, M=9, ep=2",
		"mk_tcgen05_mxfp8_gemm",
		"mk_grouped_moe_gemm_bf16",
		"mk_nvlink_ep_dispatch",
		"mk_nvls_multimem_allreduce_bf16",
	} {
		if !strings.Contains(planOut, want) {
			t.Errorf("mk plan output missing %q:\n%s", want, planOut)
		}
	}

	stdout.Reset()
	stderr.Reset()
	outFile := filepath.Join(t.TempDir(), "kernel.ptx")
	if err := runCompileCmd([]string{
		"-preset", "small",
		"-arch", "sm_103a",
		"-emit", "ptx",
		"-tile-m", "64",
		"-tile-n", "128",
		"-tile-k", "32",
		"-out", outFile,
	}, &stdout, &stderr); err != nil {
		t.Fatalf("runCompileCmd (ptx) failed: %v", err)
	}

	stdout.Reset()
	stderr.Reset()
	if err := runCompileCmd([]string{"-arch", "sm_103a", "-emit", "cu"}, &stdout, &stderr); err != nil {
		t.Fatalf("runCompileCmd (cu) failed: %v", err)
	}
	if !strings.Contains(stdout.String(), "mk_gemv_bf16_vec8") {
		t.Errorf("mk compile -emit cu missing mk_gemv_bf16_vec8")
	}
}
