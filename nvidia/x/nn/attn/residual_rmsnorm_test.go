package attn

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	nnhostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
)

func fillDeterministicF32(n int, scale float32, seed int) []float32 {
	out := make([]float32, n)
	for i := range out {
		v := float32(((i*37+seed*17)%101)-50) / 50.0
		out[i] = v * scale
	}
	return out
}

func encodeF32LE(vals []float32) []byte {
	b := make([]byte, 4*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(v))
	}
	return b
}

func decodeF32LE(b []byte) []float32 {
	vals := make([]float32, len(b)/4)
	for i := range vals {
		vals[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return vals
}

func decodeU16LE(b []byte) []uint16 {
	vals := make([]uint16, len(b)/2)
	for i := range vals {
		vals[i] = binary.LittleEndian.Uint16(b[2*i:])
	}
	return vals
}

func maxRelAbsDiffF32(got, want []float32) (maxAbs, maxRel float64, worstIdx int) {
	worstIdx = -1
	for i := range want {
		g, w := float64(got[i]), float64(want[i])
		if math.IsNaN(g) || math.IsInf(g, 0) {
			return math.Inf(1), math.Inf(1), i
		}
		absDiff := math.Abs(g - w)
		relDiff := absDiff / math.Max(1.0, math.Abs(w))
		if absDiff > maxAbs {
			maxAbs = absDiff
			worstIdx = i
		}
		if relDiff > maxRel {
			maxRel = relDiff
		}
	}
	return maxAbs, maxRel, worstIdx
}

func TestResidualRMSNormRefHandCalculated(t *testing.T) {
	// Hand-calculated 2-row check:
	// Row 0: x=[1, 2], residual=[2, 2] => r=[3, 4], mean(r^2)=12.5, eps=3.5 => rms=4.0, invRMS=0.25.
	// With weight=[2, 4]: out=[3*0.25*2, 4*0.25*4] = [1.5, 4.0].
	// Row 1: x=[0, 0], residual=[0, 0] => r=[0, 0], mean(r^2)=0, eps=3.5 => out=[0, 0].
	shape := ResidualRMSNormShape{Rows: 2, Hidden: 2, Eps: 3.5}
	x := []float32{1, 2, 0, 0}
	res := []float32{2, 2, 0, 0}
	w := []float32{2, 4}

	out, upd, err := ResidualRMSNormRef(x, res, w, shape)
	if err != nil {
		t.Fatalf("ResidualRMSNormRef: %v", err)
	}
	wantUpd := []float32{3, 4, 0, 0}
	wantOut := []float32{1.5, 4.0, 0, 0}
	for i := range wantUpd {
		if upd[i] != wantUpd[i] {
			t.Errorf("updatedResidual[%d] = %v, want %v", i, upd[i], wantUpd[i])
		}
		if math.Abs(float64(out[i]-wantOut[i])) > 1e-6 {
			t.Errorf("out[%d] = %v, want %v", i, out[i], wantOut[i])
		}
	}

	// Verify inputs were not mutated.
	if res[0] != 2 || res[1] != 2 {
		t.Fatalf("input residual mutated: %v", res)
	}

	// BF16 reference rounds exact dyadic values losslessly.
	outBF16, updBF16, err := ResidualRMSNormRefBF16(x, res, w, shape)
	if err != nil {
		t.Fatalf("ResidualRMSNormRefBF16: %v", err)
	}
	for i := range wantOut {
		if updBF16[i] != wantUpd[i] {
			t.Errorf("bf16 updatedResidual[%d] = %v, want %v", i, updBF16[i], wantUpd[i])
		}
		gotF := BF16ToFloat32(outBF16[i])
		if gotF != wantOut[i] {
			t.Errorf("bf16 out[%d] = %v (0x%04x), want %v", i, gotF, outBF16[i], wantOut[i])
		}
	}
}

func TestResidualRMSNormRefShapesAndBF16RNE(t *testing.T) {
	// Test both aligned Llama shapes and odd unaligned tail shapes.
	shapes := []ResidualRMSNormShape{
		{Rows: 1, Hidden: 1, Eps: 1e-5},
		{Rows: 3, Hidden: 13, Eps: 1e-5},
		{Rows: 4, Hidden: 129, Eps: 1e-5},
		{Rows: 2, Hidden: 255, Eps: 1e-6},
		{Rows: 2, Hidden: 2048, Eps: 1e-5},
		{Rows: 2, Hidden: 4096, Eps: 1e-5},
		{Rows: 1, Hidden: 8192, Eps: 1e-5},
	}

	compared := 0
	for _, sh := range shapes {
		n := sh.Rows * sh.Hidden
		x := fillDeterministicF32(n, 1.5, sh.Hidden)
		res := fillDeterministicF32(n, 0.75, sh.Rows+3)
		w := fillDeterministicF32(sh.Hidden, 0.5, 7)
		for i := range w {
			w[i] += 1.0
		}

		out, upd, err := ResidualRMSNormRef(x, res, w, sh)
		if err != nil {
			t.Fatalf("shape %+v: %v", sh, err)
		}
		outBF16, _, err := ResidualRMSNormRefBF16(x, res, w, sh)
		if err != nil {
			t.Fatalf("shape %+v bf16: %v", sh, err)
		}
		if len(out) != n || len(upd) != n || len(outBF16) != n {
			t.Fatalf("shape %+v: lengths out=%d upd=%d bf16=%d, want %d", sh, len(out), len(upd), len(outBF16), n)
		}
		for i := range out {
			wantR := float32(float64(x[i]) + float64(res[i]))
			if upd[i] != wantR {
				t.Fatalf("shape %+v: upd[%d]=%v, want %v", sh, i, upd[i], wantR)
			}
			if math.IsNaN(float64(out[i])) || math.IsInf(float64(out[i]), 0) {
				t.Fatalf("shape %+v: non-finite out[%d]=%v", sh, i, out[i])
			}
			if outBF16[i] != Float32ToBF16RNE(out[i]) {
				t.Fatalf("shape %+v: bf16[%d]=0x%04x, want 0x%04x", sh, i, outBF16[i], Float32ToBF16RNE(out[i]))
			}
			compared++
		}
	}
	if compared < 10000 {
		t.Fatalf("compared %d elements, want >= 10000", compared)
	}

	// Verify RNE tie-to-even rounding specifically.
	// 1.0 in fp32 = 0x3f800000 -> bf16 0x3f80 (even lsb=0).
	// Halfway to next bf16 (0x3f808000) must round to even (0x3f80).
	// Next odd bf16 is 0x3f810000; halfway (0x3f818000) must round to even (0x3f82).
	if got := Float32ToBF16RNE(math.Float32frombits(0x3f808000)); got != 0x3f80 {
		t.Errorf("RNE even tie 0x3f808000 -> 0x%04x, want 0x3f80", got)
	}
	if got := Float32ToBF16RNE(math.Float32frombits(0x3f818000)); got != 0x3f82 {
		t.Errorf("RNE odd tie 0x3f818000 -> 0x%04x, want 0x3f82", got)
	}
	if got := Float32ToBF16RNE(float32(math.Inf(1))); got != 0x7f80 {
		t.Errorf("BF16(+Inf) = 0x%04x, want 0x7f80", got)
	}
	if got := Float32ToBF16RNE(float32(math.NaN())); (got & 0x7fc0) != 0x7fc0 {
		t.Errorf("BF16(NaN) = 0x%04x, want quiet NaN", got)
	}
}

func TestResidualRMSNormTrafficAndRoofline(t *testing.T) {
	for _, bf16 := range []bool{false, true} {
		sh := ResidualRMSNormShape{Rows: 1024, Hidden: 4096, Eps: 1e-5}
		tm, err := ResidualRMSNormTraffic(sh, bf16)
		if err != nil {
			t.Fatalf("ResidualRMSNormTraffic(bf16=%v): %v", bf16, err)
		}
		n := int64(sh.Rows) * int64(sh.Hidden)
		h := int64(sh.Hidden)
		outBytes := int64(4)
		if bf16 {
			outBytes = 2
		}
		wantUnfused := (16+outBytes)*n + 4*h
		wantFused := (12+outBytes)*n + 4*h
		wantTwoPass := wantUnfused + 4*n
		wantFLOPs := 5*n + 3*int64(sh.Rows)

		if tm.UnfusedBytes != wantUnfused {
			t.Errorf("bf16=%v UnfusedBytes = %d, want %d", bf16, tm.UnfusedBytes, wantUnfused)
		}
		if tm.FusedBytes != wantFused {
			t.Errorf("bf16=%v FusedBytes = %d, want %d", bf16, tm.FusedBytes, wantFused)
		}
		if tm.UnfusedTwoPassBytes != wantTwoPass {
			t.Errorf("bf16=%v UnfusedTwoPassBytes = %d, want %d", bf16, tm.UnfusedTwoPassBytes, wantTwoPass)
		}
		if tm.FLOPs != wantFLOPs {
			t.Errorf("bf16=%v FLOPs = %d, want %d", bf16, tm.FLOPs, wantFLOPs)
		}
		if !(tm.FusedBytes < tm.UnfusedBytes && tm.UnfusedBytes < tm.UnfusedTwoPassBytes) {
			t.Errorf("bf16=%v traffic ordering violated: fused=%d unfused=%d twoPass=%d",
				bf16, tm.FusedBytes, tm.UnfusedBytes, tm.UnfusedTwoPassBytes)
		}
		if !(tm.FusedArithmeticIntensity > tm.UnfusedArithmeticIntensity) {
			t.Errorf("bf16=%v fused intensity %v <= unfused %v", bf16, tm.FusedArithmeticIntensity, tm.UnfusedArithmeticIntensity)
		}
		if !(tm.TheoreticalSpeedup > 1.2) {
			t.Errorf("bf16=%v theoretical speedup = %v, want > 1.2", bf16, tm.TheoreticalSpeedup)
		}
		if !(tm.TwoPassTheoreticalSpeedup > 1.49) {
			t.Errorf("bf16=%v two-pass theoretical speedup = %v, want > 1.49", bf16, tm.TwoPassTheoreticalSpeedup)
		}

		// GB10 sm_121a measured ceiling via obsmodel.LookupCeiling.
		rf, err := tm.Roofline("sm_121a", obsmodel.DeviceResident)
		if err != nil {
			t.Fatalf("Roofline(sm_121a): %v", err)
		}
		if rf.PeakMemoryGBps != 239.6 {
			t.Errorf("GB10 PeakMemoryGBps = %v, want 239.6", rf.PeakMemoryGBps)
		}
		if rf.MemoryProvenance != obsmodel.Measured {
			t.Errorf("GB10 MemoryProvenance = %q, want %q", rf.MemoryProvenance, obsmodel.Measured)
		}
		if rf.FusedLimitingAxis != obsmodel.MemoryLimited || rf.UnfusedLimitingAxis != obsmodel.MemoryLimited {
			t.Errorf("expected memory-limited axes, got fused=%q unfused=%q", rf.FusedLimitingAxis, rf.UnfusedLimitingAxis)
		}
		if !(rf.FusedMinNs < rf.UnfusedMinNs) {
			t.Errorf("FusedMinNs %v >= UnfusedMinNs %v", rf.FusedMinNs, rf.UnfusedMinNs)
		}
		wantFusedNs := float64(tm.FusedBytes) / 239.6
		if math.Abs(rf.FusedMinNs-wantFusedNs) > 1e-6 {
			t.Errorf("FusedMinNs = %v, want %v", rf.FusedMinNs, wantFusedNs)
		}

		// Host page-table residency on GB10 uses 162.4 GB/s ceiling (slower floor).
		rfHost, err := tm.Roofline("sm_121a", obsmodel.HostPageTableResident)
		if err != nil {
			t.Fatalf("Roofline(sm_121a, host): %v", err)
		}
		if rfHost.PeakMemoryGBps != 162.4 || !(rfHost.FusedMinNs > rf.FusedMinNs) {
			t.Errorf("HostPageTable roofline = %+v, want 162.4 GB/s and slower floor than device", rfHost)
		}

		// Unknown architecture must fail cleanly.
		if _, err := tm.Roofline("sm_999", obsmodel.DeviceResident); err == nil {
			t.Errorf("Roofline(sm_999) succeeded, want error")
		}
	}
}

func TestResidualRMSNormHardwareStatus(t *testing.T) {
	for _, known := range []string{"sm_121a", "sm_121", "sm_90a", "sm_80"} {
		err := ResidualRMSNormHardwareStatus(known)
		if !errors.Is(err, cuda.ErrHardwarePending) {
			t.Errorf("ResidualRMSNormHardwareStatus(%q) = %v, want ErrHardwarePending", known, err)
		}
		if errors.Is(err, cuda.ErrUnsupported) {
			t.Errorf("ResidualRMSNormHardwareStatus(%q) unexpectedly matched ErrUnsupported", known)
		}
	}
	for _, unknown := range []string{"", "sm_999", "not_a_gpu"} {
		err := ResidualRMSNormHardwareStatus(unknown)
		if !errors.Is(err, cuda.ErrUnsupported) {
			t.Errorf("ResidualRMSNormHardwareStatus(%q) = %v, want ErrUnsupported", unknown, err)
		}
		if errors.Is(err, cuda.ErrHardwarePending) {
			t.Errorf("ResidualRMSNormHardwareStatus(%q) unexpectedly matched ErrHardwarePending", unknown)
		}
	}
}

func TestResidualRMSNormValidationNegative(t *testing.T) {
	badShapes := []struct {
		name  string
		shape ResidualRMSNormShape
	}{
		{"zero rows", ResidualRMSNormShape{Rows: 0, Hidden: 16, Eps: 1e-5}},
		{"negative rows", ResidualRMSNormShape{Rows: -1, Hidden: 16, Eps: 1e-5}},
		{"zero hidden", ResidualRMSNormShape{Rows: 2, Hidden: 0, Eps: 1e-5}},
		{"negative hidden", ResidualRMSNormShape{Rows: 2, Hidden: -4, Eps: 1e-5}},
		{"zero eps", ResidualRMSNormShape{Rows: 2, Hidden: 16, Eps: 0}},
		{"negative eps", ResidualRMSNormShape{Rows: 2, Hidden: 16, Eps: -1e-5}},
		{"nan eps", ResidualRMSNormShape{Rows: 2, Hidden: 16, Eps: float32(math.NaN())}},
		{"inf eps", ResidualRMSNormShape{Rows: 2, Hidden: 16, Eps: float32(math.Inf(1))}},
		{"overflow", ResidualRMSNormShape{Rows: math.MaxInt, Hidden: 2, Eps: 1e-5}},
	}
	for _, tc := range badShapes {
		t.Run(tc.name, func(t *testing.T) {
			if err := tc.shape.Validate(); !errors.Is(err, ErrInvalidConfig) {
				t.Errorf("Validate(%+v) = %v, want ErrInvalidConfig", tc.shape, err)
			}
			if _, err := ResidualRMSNormTraffic(tc.shape, false); !errors.Is(err, ErrInvalidConfig) {
				t.Errorf("ResidualRMSNormTraffic(%+v) = %v, want ErrInvalidConfig", tc.shape, err)
			}
		})
	}

	good := ResidualRMSNormShape{Rows: 2, Hidden: 4, Eps: 1e-5}
	okX := make([]float32, 8)
	okR := make([]float32, 8)
	okW := []float32{1, 1, 1, 1}

	// Length mismatches.
	if _, _, err := ResidualRMSNormRef(okX[:7], okR, okW, good); err == nil {
		t.Error("short x accepted")
	}
	if _, _, err := ResidualRMSNormRef(okX, okR[:7], okW, good); err == nil {
		t.Error("short residual accepted")
	}
	if _, _, err := ResidualRMSNormRef(okX, okR, okW[:3], good); err == nil {
		t.Error("short weight accepted")
	}

	// Non-finite values in each input.
	for _, badVal := range []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))} {
		bx := append([]float32(nil), okX...)
		bx[3] = badVal
		if _, _, err := ResidualRMSNormRef(bx, okR, okW, good); err == nil {
			t.Errorf("non-finite x (%v) accepted", badVal)
		}
		br := append([]float32(nil), okR...)
		br[5] = badVal
		if _, _, err := ResidualRMSNormRef(okX, br, okW, good); err == nil {
			t.Errorf("non-finite residual (%v) accepted", badVal)
		}
		bw := append([]float32(nil), okW...)
		bw[1] = badVal
		if _, _, err := ResidualRMSNormRef(okX, okR, bw, good); err == nil {
			t.Errorf("non-finite weight (%v) accepted", badVal)
		}
	}
}

func TestResidualRMSNormSourceInvariants(t *testing.T) {
	allSources := UnfusedResidualAddSource + "\n" + UnfusedRMSNormSource + "\n" + FusedResidualRMSNormSource
	if strings.Contains(allSources, "#include") {
		t.Fatal("CUDA sources must be self-contained for pure NVRTC without #include directives")
	}

	requiredTokens := map[string][]string{
		"UnfusedResidualAddSource": {
			"extern \"C\" __global__ void residual_add_f32",
			"float4",
			"tail_start",
		},
		"UnfusedRMSNormSource": {
			"extern \"C\" __global__ void rmsnorm_unfused_f32",
			"extern \"C\" __global__ void rmsnorm_unfused_f32_to_bf16",
			"float4",
			"__shfl_down_sync",
			"__syncthreads",
			"rsqrtf",
			"rmsnorm_f32_to_bf16_rn",
			"tail_start",
		},
		"FusedResidualRMSNormSource": {
			"extern \"C\" __global__ void fused_residual_rmsnorm_f32",
			"extern \"C\" __global__ void fused_residual_rmsnorm_bf16",
			"extern __shared__ float smem[];",
			"float4",
			"__shfl_down_sync",
			"__syncthreads",
			"rsqrtf",
			"rmsnorm_f32_to_bf16_rn",
			"tail_start",
			"use_smem",
		},
	}
	sources := map[string]string{
		"UnfusedResidualAddSource":   UnfusedResidualAddSource,
		"UnfusedRMSNormSource":       UnfusedRMSNormSource,
		"FusedResidualRMSNormSource": FusedResidualRMSNormSource,
	}
	for name, tokens := range requiredTokens {
		src := sources[name]
		for _, tok := range tokens {
			if !strings.Contains(src, tok) {
				t.Errorf("%s missing required token %q", name, tok)
			}
		}
	}

	// Verify shared memory sizing helper stays within 48 KiB default dynamic smem.
	for _, hidden := range []int{129, 2048, 4096, 8192, MaxResidualRMSNormSmemFloats} {
		bytes, floats := ResidualRMSNormSharedBytes(hidden)
		if floats != hidden {
			t.Errorf("hidden=%d: smemFloats=%d, want %d", hidden, floats, hidden)
		}
		if bytes > 49152 || bytes != (residualRMSNormSmemHeaderFloats+hidden)*4 {
			t.Errorf("hidden=%d: smemBytes=%d out of default 48 KiB budget", hidden, bytes)
		}
	}
	bytesBig, floatsBig := ResidualRMSNormSharedBytes(MaxResidualRMSNormSmemFloats + 1)
	if floatsBig != 0 || bytesBig != residualRMSNormSmemHeaderFloats*4 {
		t.Errorf("oversized hidden: got (%d, %d), want (%d, 0)", bytesBig, floatsBig, residualRMSNormSmemHeaderFloats*4)
	}
}

func runResidualRMSNormEmu(t *testing.T, src, launch string, x, res, weight []float32, outBytes int) (outRaw []byte, updRes []float32) {
	t.Helper()
	p := nnhostemu.Program{
		Source: src,
		Launch: launch,
		Buffers: []nnhostemu.Buffer{
			{Name: "x", CType: "float", Data: encodeF32LE(x)},
			{Name: "residual", CType: "float", Data: encodeF32LE(res)},
			{Name: "weight", CType: "float", Data: encodeF32LE(weight)},
			{Name: "out", CType: "unsigned char", Data: nnhostemu.Poison(outBytes)},
		},
		CheckStatus: true,
	}
	resMap, err := nnhostemu.Run(context.Background(), t.TempDir(), p)
	if errors.Is(err, nnhostemu.ErrNoCompiler) {
		t.Fatalf("host C++ compiler required for hostemu verification: %v", err)
	}
	if err != nil {
		t.Fatalf("hostemu run failed: %v", err)
	}
	return resMap["out"], decodeF32LE(resMap["residual"])
}

func TestResidualRMSNormHostEmuParity(t *testing.T) {
	combinedSrc := UnfusedResidualAddSource + "\n" + UnfusedRMSNormSource + "\n" + FusedResidualRMSNormSource

	type emuCase struct {
		name        string
		shape       ResidualRMSNormShape
		threads     int
		forceNoSmem bool
		x, res, w   []float32
		wantF32     []float32
		wantUpd     []float32
		wantBF16    []uint16
	}
	cases := []emuCase{
		{
			name:    "aligned_multiwarp_256",
			shape:   ResidualRMSNormShape{Rows: 3, Hidden: 256, Eps: 1e-5},
			threads: 256,
		},
		{
			name:    "unaligned_odd_tail_129",
			shape:   ResidualRMSNormShape{Rows: 3, Hidden: 129, Eps: 1e-5},
			threads: 128,
		},
		{
			name:        "aligned_global_fallback_no_smem_cache",
			shape:       ResidualRMSNormShape{Rows: 2, Hidden: 128, Eps: 1e-5},
			threads:     64,
			forceNoSmem: true,
		},
	}

	// Build a single hostemu translation unit executing all 3 shapes x 4 kernels
	// (unfused f32, fused f32, fused bf16, unfused bf16) into independent buffers
	// so the full parity matrix compiles once and finishes well under 1 minute.
	var bufs []nnhostemu.Buffer
	var launches []string
	for ci := range cases {
		tc := &cases[ci]
		n := tc.shape.Rows * tc.shape.Hidden
		tc.x = fillDeterministicF32(n, 1.25, tc.shape.Hidden)
		tc.res = fillDeterministicF32(n, 0.8, tc.shape.Rows+11)
		tc.w = fillDeterministicF32(tc.shape.Hidden, 0.4, 19)
		for i := range tc.w {
			tc.w[i] += 1.0
		}
		var err error
		tc.wantF32, tc.wantUpd, err = ResidualRMSNormRef(tc.x, tc.res, tc.w, tc.shape)
		if err != nil {
			t.Fatalf("%s ResidualRMSNormRef: %v", tc.name, err)
		}
		tc.wantBF16, _, err = ResidualRMSNormRefBF16(tc.x, tc.res, tc.w, tc.shape)
		if err != nil {
			t.Fatalf("%s ResidualRMSNormRefBF16: %v", tc.name, err)
		}

		smemBytes, smemFloats := ResidualRMSNormSharedBytes(tc.shape.Hidden)
		if tc.forceNoSmem {
			smemBytes = residualRMSNormSmemHeaderFloats * 4
			smemFloats = 0
		}
		unfusedGrid := (n + tc.threads - 1) / tc.threads

		p := fmt.Sprintf("c%d_", ci)
		bufs = append(bufs,
			nnhostemu.Buffer{Name: p + "x", CType: "float", Data: encodeF32LE(tc.x)},
			nnhostemu.Buffer{Name: p + "w", CType: "float", Data: encodeF32LE(tc.w)},
			nnhostemu.Buffer{Name: p + "r_uf32", CType: "float", Data: encodeF32LE(tc.res)},
			nnhostemu.Buffer{Name: p + "o_uf32", CType: "float", Data: nnhostemu.Poison(n * 4)},
			nnhostemu.Buffer{Name: p + "r_ff32", CType: "float", Data: encodeF32LE(tc.res)},
			nnhostemu.Buffer{Name: p + "o_ff32", CType: "float", Data: nnhostemu.Poison(n * 4)},
			nnhostemu.Buffer{Name: p + "r_fbf16", CType: "float", Data: encodeF32LE(tc.res)},
			nnhostemu.Buffer{Name: p + "o_fbf16", CType: "unsigned short", Data: nnhostemu.Poison(n * 2)},
			nnhostemu.Buffer{Name: p + "r_ubf16", CType: "float", Data: encodeF32LE(tc.res)},
			nnhostemu.Buffer{Name: p + "o_ubf16", CType: "unsigned short", Data: nnhostemu.Poison(n * 2)},
		)
		launches = append(launches,
			fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), 0, residual_add_f32, %sx, %sr_uf32, %d)",
				unfusedGrid, tc.threads, p, p, n),
			fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), 0, rmsnorm_unfused_f32, %sr_uf32, %sw, %so_uf32, %d, %d, %gf)",
				tc.shape.Rows, tc.threads, p, p, p, tc.shape.Rows, tc.shape.Hidden, tc.shape.Eps),
			fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), %d, fused_residual_rmsnorm_f32, %sx, %sr_ff32, %sw, %so_ff32, %d, %d, %gf, %d)",
				tc.shape.Rows, tc.threads, smemBytes, p, p, p, p, tc.shape.Rows, tc.shape.Hidden, tc.shape.Eps, smemFloats),
			fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), %d, fused_residual_rmsnorm_bf16, %sx, %sr_fbf16, %sw, %so_fbf16, %d, %d, %gf, %d)",
				tc.shape.Rows, tc.threads, smemBytes, p, p, p, p, tc.shape.Rows, tc.shape.Hidden, tc.shape.Eps, smemFloats),
			fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), 0, residual_add_f32, %sx, %sr_ubf16, %d)",
				unfusedGrid, tc.threads, p, p, n),
			fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), 0, rmsnorm_unfused_f32_to_bf16, %sr_ubf16, %sw, %so_ubf16, %d, %d, %gf)",
				tc.shape.Rows, tc.threads, p, p, p, tc.shape.Rows, tc.shape.Hidden, tc.shape.Eps),
		)
	}

	outMap, err := nnhostemu.Run(context.Background(), t.TempDir(), nnhostemu.Program{
		Source:      combinedSrc,
		Launch:      strings.Join(launches, ";\n    "),
		Buffers:     bufs,
		CheckStatus: true,
	})
	if errors.Is(err, nnhostemu.ErrNoCompiler) {
		t.Fatalf("host C++ compiler required for hostemu verification: %v", err)
	}
	if err != nil {
		t.Fatalf("hostemu parity batch failed: %v", err)
	}

	for ci, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := fmt.Sprintf("c%d_", ci)

			// 1. Unfused 2-kernel FP32 baseline.
			if absErr, _, idx := maxRelAbsDiffF32(decodeF32LE(outMap[p+"r_uf32"]), tc.wantUpd); absErr > 1e-6 {
				t.Fatalf("unfused f32 residual mismatch at %d: maxAbs=%g", idx, absErr)
			}
			if absErr, relErr, idx := maxRelAbsDiffF32(decodeF32LE(outMap[p+"o_uf32"]), tc.wantF32); absErr > 1e-5 && relErr > 1e-5 {
				t.Fatalf("unfused f32 output mismatch at %d: maxAbs=%g maxRel=%g", idx, absErr, relErr)
			}

			// 2. Fused single-pass FP32 kernel.
			if absErr, _, idx := maxRelAbsDiffF32(decodeF32LE(outMap[p+"r_ff32"]), tc.wantUpd); absErr > 1e-6 {
				t.Fatalf("fused f32 residual mismatch at %d: maxAbs=%g", idx, absErr)
			}
			if absErr, relErr, idx := maxRelAbsDiffF32(decodeF32LE(outMap[p+"o_ff32"]), tc.wantF32); absErr > 1e-5 && relErr > 1e-5 {
				t.Fatalf("fused f32 output mismatch at %d: maxAbs=%g maxRel=%g", idx, absErr, relErr)
			}

			// 3. Fused single-pass BF16 kernel.
			if absErr, _, idx := maxRelAbsDiffF32(decodeF32LE(outMap[p+"r_fbf16"]), tc.wantUpd); absErr > 1e-6 {
				t.Fatalf("fused bf16 residual mismatch at %d: maxAbs=%g", idx, absErr)
			}
			gotFusedBF16 := decodeU16LE(outMap[p+"o_fbf16"])
			for i := range tc.wantBF16 {
				diff := int(gotFusedBF16[i]) - int(tc.wantBF16[i])
				if diff < 0 {
					diff = -diff
				}
				if diff > 1 {
					t.Fatalf("fused bf16 output mismatch at %d: got 0x%04x (%g), want 0x%04x (%g)",
						i, gotFusedBF16[i], BF16ToFloat32(gotFusedBF16[i]), tc.wantBF16[i], BF16ToFloat32(tc.wantBF16[i]))
				}
			}

			// 4. Unfused 2-kernel BF16 baseline.
			gotUnfusedBF16 := decodeU16LE(outMap[p+"o_ubf16"])
			for i := range tc.wantBF16 {
				diff := int(gotUnfusedBF16[i]) - int(tc.wantBF16[i])
				if diff < 0 {
					diff = -diff
				}
				if diff > 1 {
					t.Fatalf("unfused bf16 output mismatch at %d: got 0x%04x, want 0x%04x", i, gotUnfusedBF16[i], tc.wantBF16[i])
				}
			}
		})
	}
}

func TestResidualRMSNormPlantedMutants(t *testing.T) {
	// Mutant 1: dropping + eps on zero input must produce Inf/NaN and FAIL parity.
	t.Run("drop_eps_on_zero_input", func(t *testing.T) {
		t.Parallel()
		shape := ResidualRMSNormShape{Rows: 1, Hidden: 64, Eps: 1e-5}
		zeros := make([]float32, 64)
		w := make([]float32, 64)
		for i := range w {
			w[i] = 1.0
		}
		wantOut, _, err := ResidualRMSNormRef(zeros, zeros, w, shape)
		if err != nil {
			t.Fatal(err)
		}
		mutatedSrc := strings.Replace(FusedResidualRMSNormSource, "+ eps)", "+ 0.0f)", 1)
		if mutatedSrc == FusedResidualRMSNormSource {
			t.Fatal("mutant 1 failed to apply")
		}
		smemBytes, smemFloats := ResidualRMSNormSharedBytes(shape.Hidden)
		launch := fmt.Sprintf(
			"eg_emu_launch(dim3(%d), dim3(64), %d, fused_residual_rmsnorm_f32, x, residual, weight, reinterpret_cast<float*>(out), %d, %d, %gf, %d)",
			shape.Rows, smemBytes, shape.Rows, shape.Hidden, shape.Eps, smemFloats,
		)
		gotRaw, _ := runResidualRMSNormEmu(t, mutatedSrc, launch, zeros, zeros, w, 64*4)
		got := decodeF32LE(gotRaw)
		absErr, _, _ := maxRelAbsDiffF32(got, wantOut)
		if !math.IsInf(absErr, 1) {
			t.Fatalf("drop-eps mutant escaped parity: got[0]=%v maxAbs=%v, want non-finite failure", got[0], absErr)
		}
	})

	// Mutant 2: omitting residual write-back must FAIL residual parity.
	t.Run("drop_residual_update", func(t *testing.T) {
		t.Parallel()
		shape := ResidualRMSNormShape{Rows: 2, Hidden: 128, Eps: 1e-5}
		n := shape.Rows * shape.Hidden
		x := fillDeterministicF32(n, 1.0, 5)
		res := fillDeterministicF32(n, 0.5, 9)
		w := make([]float32, shape.Hidden)
		for i := range w {
			w[i] = 1.0
		}
		_, wantUpd, err := ResidualRMSNormRef(x, res, w, shape)
		if err != nil {
			t.Fatal(err)
		}
		mutatedSrc := strings.Replace(FusedResidualRMSNormSource, "rr4[i] = r;", "// mutant: dropped residual store", 1)
		if mutatedSrc == FusedResidualRMSNormSource {
			t.Fatal("mutant 2a failed to apply")
		}
		smemBytes, smemFloats := ResidualRMSNormSharedBytes(shape.Hidden)
		launch := fmt.Sprintf(
			"eg_emu_launch(dim3(%d), dim3(128), %d, fused_residual_rmsnorm_f32, x, residual, weight, reinterpret_cast<float*>(out), %d, %d, %gf, %d)",
			shape.Rows, smemBytes, shape.Rows, shape.Hidden, shape.Eps, smemFloats,
		)
		_, gotUpd := runResidualRMSNormEmu(t, mutatedSrc, launch, x, res, w, n*4)
		absErr, _, _ := maxRelAbsDiffF32(gotUpd, wantUpd)
		if !(absErr > 0.1) {
			t.Fatalf("dropped-residual-store mutant escaped parity: maxAbs=%g", absErr)
		}
	})

	// Mutant 3: dropping cross-warp reduction on multi-warp hidden dim must FAIL output parity.
	t.Run("drop_cross_warp_reduction", func(t *testing.T) {
		t.Parallel()
		shape := ResidualRMSNormShape{Rows: 2, Hidden: 256, Eps: 1e-5}
		n := shape.Rows * shape.Hidden
		x := fillDeterministicF32(n, 1.0, 13)
		res := fillDeterministicF32(n, 1.0, 29)
		w := make([]float32, shape.Hidden)
		for i := range w {
			w[i] = 1.0
		}
		wantOut, _, err := ResidualRMSNormRef(x, res, w, shape)
		if err != nil {
			t.Fatal(err)
		}
		const target = "float total_sq = (lane < nwarps) ? warp_red[lane] : 0.0f;"
		const mutant = "float total_sq = (lane == 0) ? warp_red[0] : 0.0f;"
		mutatedSrc := strings.Replace(FusedResidualRMSNormSource, target, mutant, 1)
		if mutatedSrc == FusedResidualRMSNormSource {
			t.Fatal("mutant 2b failed to apply")
		}
		smemBytes, smemFloats := ResidualRMSNormSharedBytes(shape.Hidden)
		launch := fmt.Sprintf(
			"eg_emu_launch(dim3(%d), dim3(256), %d, fused_residual_rmsnorm_f32, x, residual, weight, reinterpret_cast<float*>(out), %d, %d, %gf, %d)",
			shape.Rows, smemBytes, shape.Rows, shape.Hidden, shape.Eps, smemFloats,
		)
		gotRaw, _ := runResidualRMSNormEmu(t, mutatedSrc, launch, x, res, w, n*4)
		gotOut := decodeF32LE(gotRaw)
		absErr, _, _ := maxRelAbsDiffF32(gotOut, wantOut)
		if !(absErr > 0.1) {
			t.Fatalf("dropped-cross-warp mutant escaped parity: maxAbs=%g", absErr)
		}
	})
}
