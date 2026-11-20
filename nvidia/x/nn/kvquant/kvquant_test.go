// SPDX-License-Identifier: Apache-2.0

package kvquant_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/kvquant"
)

// TestGateE2M1RoundToNearestEven is Gate (d): verifies E2M1 encoding on all 7
// positive and 7 negative midpoints, all 16 exact grid values, and saturation.
// Mutant: round-half-away instead of round-half-even MUST fail this test.
func TestGateE2M1RoundToNearestEven(t *testing.T) {
	// Hand-computed from PTX cvt.rn.satfinite.e2m1x2.f32:
	// Grid: 0:0.0, 1:0.5, 2:1.0, 3:1.5, 4:2.0, 5:3.0, 6:4.0, 7:6.0.
	// Ties at even lower code (0, 2, 4, 6) round DOWN; ties at odd lower code
	// (1, 3, 5) round UP to the next even code.
	cases := []struct {
		name     string
		in       float32
		wantCode uint8
		wantVal  float32
	}{
		// Positive midpoints
		{"+0.25_tie_to_0", 0.25, 0x0, 0.0},
		{"+0.75_tie_to_1", 0.75, 0x2, 1.0},
		{"+1.25_tie_to_1", 1.25, 0x2, 1.0},
		{"+1.75_tie_to_2", 1.75, 0x4, 2.0},
		{"+2.50_tie_to_2", 2.50, 0x4, 2.0},
		{"+3.50_tie_to_4", 3.50, 0x6, 4.0},
		{"+5.00_tie_to_4", 5.00, 0x6, 4.0},
		// Negative midpoints
		{"-0.25_tie_to_-0", -0.25, 0x8, 0.0},
		{"-0.75_tie_to_-1", -0.75, 0xA, -1.0},
		{"-1.25_tie_to_-1", -1.25, 0xA, -1.0},
		{"-1.75_tie_to_-2", -1.75, 0xC, -2.0},
		{"-2.50_tie_to_-2", -2.50, 0xC, -2.0},
		{"-3.50_tie_to_-4", -3.50, 0xE, -4.0},
		{"-5.00_tie_to_-4", -5.00, 0xE, -4.0},
		// Just past even midpoints -> round up to odd code
		{"+0.25_up", math.Nextafter32(0.25, 1), 0x1, 0.5},
		{"+1.25_up", math.Nextafter32(1.25, 2), 0x3, 1.5},
		{"+2.50_up", math.Nextafter32(2.50, 3), 0x5, 3.0},
		{"+5.00_up", math.Nextafter32(5.00, 6), 0x7, 6.0},
		// Just below odd midpoints -> stay on odd code
		{"+0.75_down", math.Nextafter32(0.75, 0), 0x1, 0.5},
		{"+1.75_down", math.Nextafter32(1.75, 0), 0x3, 1.5},
		{"+3.50_down", math.Nextafter32(3.50, 0), 0x5, 3.0},
		// Saturation
		{"+100_sat", 100.0, 0x7, 6.0},
		{"-100_sat", -100.0, 0xF, -6.0},
		{"+Inf_sat", float32(math.Inf(1)), 0x7, 6.0},
		{"-Inf_sat", float32(math.Inf(-1)), 0xF, -6.0},
		// Negative zero preserves sign bit
		{"-0.0", float32(math.Copysign(0, -1)), 0x8, 0.0},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gotCode := kvquant.EncodeE2M1(tc.in)
			if gotCode != tc.wantCode {
				t.Errorf("EncodeE2M1(%v) = %#x (val %v), want %#x (val %v)",
					tc.in, gotCode, kvquant.DecodeE2M1(gotCode), tc.wantCode, tc.wantVal)
			}
			gotVal := kvquant.DecodeE2M1(gotCode)
			if gotVal != tc.wantVal {
				t.Errorf("DecodeE2M1(%#x) = %v, want %v", gotCode, gotVal, tc.wantVal)
			}
		})
	}

	// Exact grid round-trip for all 16 codes.
	for code := uint8(0); code < 16; code++ {
		v := kvquant.DecodeE2M1(code)
		got := kvquant.EncodeE2M1(v)
		if got != code {
			t.Errorf("grid round-trip code %#x (val %v): got %#x", code, v, got)
		}
	}
}

// TestGateZeroBlockScale is Gate (e): verifies all-zero blocks receive the
// exact spec scale (NVFP4: 0x00 = 0.0; MXFP4: 0x00 = 2^-127, never NaN or 1.0)
// and all-zero nibbles, and dequantize to exact finite zeros.
// Mutant: wrong scale for a block of zeros MUST fail this test.
func TestGateZeroBlockScale(t *testing.T) {
	zeros16 := make([]float32, 16)
	for _, tc := range []struct {
		name string
		fn   func([]float32) (kvquant.Block, error)
	}{
		{"NVFP4", kvquant.QuantizeNVFP4},
		{"NVFP4Search", kvquant.QuantizeNVFP4Search},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b, err := tc.fn(zeros16)
			if err != nil {
				t.Fatalf("quantize zeros: %v", err)
			}
			if len(b.Scales) != 1 || b.Scales[0] != 0x00 {
				t.Fatalf("zero block scale = %#v, want [0x00]", b.Scales)
			}
			for i, pb := range b.Packed {
				if pb != 0 {
					t.Errorf("zero block packed[%d] = %#02x, want 0x00", i, pb)
				}
			}
			out, err := b.Dequantize()
			if err != nil {
				t.Fatalf("Dequantize: %v", err)
			}
			for i, v := range out {
				if v != 0 || math.IsNaN(float64(v)) {
					t.Errorf("out[%d] = %v, want 0", i, v)
				}
			}
		})
	}

	zeros32 := make([]float32, 32)
	for _, tc := range []struct {
		name string
		fn   func([]float32) (kvquant.Block, error)
	}{
		{"MXFP4", kvquant.QuantizeMXFP4},
		{"MXFP4Search", kvquant.QuantizeMXFP4Search},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b, err := tc.fn(zeros32)
			if err != nil {
				t.Fatalf("quantize zeros: %v", err)
			}
			if len(b.Scales) != 1 || b.Scales[0] != 0x00 {
				t.Fatalf("zero block scale = %#v, want [0x00] (2^-127)", b.Scales)
			}
			for i, pb := range b.Packed {
				if pb != 0 {
					t.Errorf("zero block packed[%d] = %#02x, want 0x00", i, pb)
				}
			}
			out, err := b.Dequantize()
			if err != nil {
				t.Fatalf("Dequantize: %v", err)
			}
			for i, v := range out {
				if v != 0 || math.IsNaN(float64(v)) {
					t.Errorf("out[%d] = %v, want 0", i, v)
				}
			}
		})
	}

	// Mixed vector: middle block is all zeros, neighbors are non-zero.
	mixed := make([]float32, 48)
	for i := 0; i < 16; i++ {
		mixed[i] = float32(i+1) * 0.25
		mixed[32+i] = -float32(i+1) * 0.5
	}
	bm, err := kvquant.QuantizeNVFP4(mixed)
	if err != nil {
		t.Fatalf("QuantizeNVFP4(mixed): %v", err)
	}
	if bm.Scales[1] != 0x00 {
		t.Errorf("mixed zero middle block scale = %#02x, want 0x00", bm.Scales[1])
	}
	if bm.Scales[0] == 0x00 || bm.Scales[2] == 0x00 {
		t.Errorf("mixed non-zero neighbor scales unexpectedly zero: %#v", bm.Scales)
	}
}

// TestGateDropResidualQuery is Gate (a): verifies dual-residual query
// quantization keeps attention output error tightly bounded relative to FP64.
// Mutant: dropping the residual query term MUST fail this test.
func TestGateDropResidualQuery(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	const (
		n = 64
		d = 64
	)
	// Construct a query with sharp magnitude spread within each 16-element
	// block (q[i%16==0] = 12.0, rest ~N(0, 1)) while keys put weight on the
	// non-spike coordinates. Single-term FP4 forces block scale 2.0 and
	// heavily rounds the rest of q; dual-residual captures the remainder.
	q := make([]float32, d)
	for i := 0; i < d; i++ {
		if i%16 == 0 {
			q[i] = 12.0
		} else {
			q[i] = float32(rng.NormFloat64()) * 1.0
		}
	}
	k := make([]float32, n*d)
	v := make([]float32, n*d)
	for i := 0; i < n; i++ {
		for j := 0; j < d; j++ {
			if j%16 != 0 {
				k[i*d+j] = float32(rng.NormFloat64()) * 1.5
			}
			v[i*d+j] = float32(rng.NormFloat64()) * 1.0
		}
	}

	// Verify dual-residual directly cuts query reconstruction MSE by >10x.
	dq, err := kvquant.QuantizeDualQuery(q, kvquant.NVFP4)
	if err != nil {
		t.Fatalf("QuantizeDualQuery: %v", err)
	}
	q1, err := dq.First.Dequantize()
	if err != nil {
		t.Fatalf("Dequantize(First): %v", err)
	}
	q2, err := dq.Second.Dequantize()
	if err != nil {
		t.Fatalf("Dequantize(Second): %v", err)
	}
	var mseSingle, mseDual float64
	for i := range q {
		e1 := float64(q[i] - q1[i])
		e2 := float64(q[i] - (q1[i] + q2[i]))
		mseSingle += e1 * e1
		mseDual += e2 * e2
	}
	mseSingle /= float64(d)
	mseDual /= float64(d)
	if mseDual >= mseSingle/10.0 {
		t.Fatalf("dual-residual MSE %g did not cut single-term MSE %g by >=10x", mseDual, mseSingle)
	}

	// Verify full decode attention with dual-residual query stays within tight
	// RMSE against FP64 (single-term query without Hadamard or with Hadamard
	// has much higher error on this vector).
	ref, err := kvquant.AttentionFP64(q, k, v, n, d)
	if err != nil {
		t.Fatalf("AttentionFP64: %v", err)
	}

	cfg := kvquant.DefaultAttentionConfig(kvquant.NVFP4)
	cfg.Hadamard = false // isolate query residual effect cleanly
	got, err := kvquant.DecodeAttention(q, k, v, n, d, cfg)
	if err != nil {
		t.Fatalf("DecodeAttention: %v", err)
	}

	rmse := sliceRMSE(got, ref)
	// Empirically: dual-residual achieves ~0.02 RMSE; dropping residual pushes
	// RMSE above ~0.08 (4x worse).
	const maxRMSE = 0.045
	if rmse > maxRMSE {
		t.Errorf("DecodeAttention RMSE with dual-residual query = %.5f, want <= %.5f", rmse, maxRMSE)
	}
}

// TestGateDropProbScaleC is Gate (b): constructed long-context case where a
// distant block of tokens has max(p_b) < 6*2^-10 (~0.00586) relative to a sink
// token. With c = 8 folded into the exponent (and adaptive kappa = 2), those
// tokens survive quantization and contribute ~11% of the output; dropping c
// causes their E4M3 scale to round to 0x00 so every token in the block vanishes.
// Mutant: dropping c (setting c = 1, kappa = 6) MUST fail this test.
func TestGateDropProbScaleC(t *testing.T) {
	// 1. Direct unit check on QuantizeProbsNVFP4 for max(p) < 6*2^-10.
	const tinyP = 0.002 // < 6 * 2^-10 = 0.005859375; c*tinyP = 0.016 <= tau (21/1024)
	pBlock := make([]float32, 16)
	for i := range pBlock {
		pBlock[i] = tinyP
	}
	qWithC, err := kvquant.QuantizeProbsNVFP4(pBlock, kvquant.ProbScaleConfig{})
	if err != nil {
		t.Fatalf("QuantizeProbsNVFP4: %v", err)
	}
	if qWithC.Scales[0] == 0x00 {
		t.Fatalf("with c=8, probability block max(p)=%v underflowed to scale 0x00", tinyP)
	}
	// Confirm that standard NVFP4 (c=1, max/6) DOES underflow this exact block.
	qNoC, err := kvquant.QuantizeNVFP4(pBlock)
	if err != nil {
		t.Fatalf("QuantizeNVFP4: %v", err)
	}
	if qNoC.Scales[0] != 0x00 {
		t.Fatalf("expected standard NVFP4 on max(p)=%v to underflow to 0x00, got %#02x", tinyP, qNoC.Scales[0])
	}

	// 2. End-to-end constructed long-context DecodeAttention test:
	// n = 256, d = 64, TileSize = 64.
	// Token 0 is an attention sink with q . k_0 / sqrt(d) = 0 -> exp(0) = 1.0, V[0] = 0.
	// Tokens 1..63 are irrelevant filler with very negative logit (-32), V = 0.
	// Tokens 64..255 (192 tokens, twelve 16-element blocks) each have k = -0.875,
	// giving logit = 64*(-0.875)/8 = -7.0, so p_i = exp(-7.0) ≈ 0.000912 < 2^-10
	// (well below 6*2^-10 = 0.00586) and V[i] = 1.0 in every channel.
	// Exact FP64 attention output is 192*exp(-7) / (1 + 192*exp(-7)) ≈ 0.149.
	// With c=8 and kappa=2, s_P = 8*0.000912/2 = 0.00365 >> 2^-10, so all 192
	// tokens survive. Dropping c alone makes even p/2 = 0.000456 < 2^-10 round
	// to E4M3 scale 0x00, so every token in tiles 1..3 vanishes -> output = 0.0.
	const (
		n = 256
		d = 64
	)
	q := make([]float32, d)
	for j := 0; j < d; j++ {
		q[j] = 1.0 // ||q||^2 = 64, sqrt(d) = 8
	}
	k := make([]float32, n*d)
	v := make([]float32, n*d)

	// Token 0: k_0 = 0 -> logit = 0, V[0] = 0.
	// Tokens 1..63: k_i = -4.0 -> q.k_i/8 = -32 (negligible weight).
	for i := 1; i < 64; i++ {
		for j := 0; j < d; j++ {
			k[i*d+j] = -4.0
		}
	}
	// Tokens 64..255: k_i = -0.875 -> logit = -7.0 -> p_i = exp(-7) ≈ 0.000912.
	for i := 64; i < n; i++ {
		for j := 0; j < d; j++ {
			k[i*d+j] = -0.875
			v[i*d+j] = 1.0
		}
	}

	ref, err := kvquant.AttentionFP64(q, k, v, n, d)
	if err != nil {
		t.Fatalf("AttentionFP64: %v", err)
	}
	if ref[0] < 0.12 || ref[0] > 0.18 {
		t.Fatalf("sanity: ref[0] = %.5f, expected ~0.149", ref[0])
	}

	cfg := kvquant.DefaultAttentionConfig(kvquant.NVFP4)
	cfg.TileSize = 64
	got, err := kvquant.DecodeAttention(q, k, v, n, d, cfg)
	if err != nil {
		t.Fatalf("DecodeAttention: %v", err)
	}

	rmse := sliceRMSE(got, ref)
	// With c=8 + adaptive kappa, output closely tracks ref (~0.149, RMSE < 0.02).
	// If c is dropped, tiles 1..3 underflow to 0x00 and output collapses to 0.0 (RMSE ~0.149).
	const maxRMSE = 0.03
	if rmse > maxRMSE {
		t.Errorf("DecodeAttention long-context underflow RMSE = %.5f (got[0]=%.5f, ref[0]=%.5f), want <= %.5f",
			rmse, got[0], ref[0], maxRMSE)
	}
}

// TestGateDropHadamard is Gate (c): key vectors with strong dynamic channel
// outliers (zero mean, so static smoothing cannot remove them) while the query
// attends to the remaining channels in the same 16-element block.
// Mutant: dropping Hadamard rotation MUST fail this test.
func TestGateDropHadamard(t *testing.T) {
	const (
		n = 64
		d = 64
	)
	// Query attends to channels 1..15 (ignoring outlier channel 0).
	// Token 17 is the matching needle (k[17, 1..15] = +1.5, V[17] = +1.0);
	// other tokens have k[i, 1..15] = -0.5, V[i] = 0.0.
	// Every token has an alternating +/-48.0 spike in channel 0 (mean 0, so
	// static smoothing cannot remove it). Without Hadamard, block 0's scale
	// is 48/6 = 8.0, so 1.5/8.0 = 0.1875 < 0.25 rounds every informative
	// channel 1..15 to 0, collapsing softmax to uniform (output ~1/64 = 0.016
	// vs ref ~0.95). With Hadamard, the spike disperses to +/-6.0 across all
	// 64 channels and the needle is retrieved accurately.
	q := make([]float32, d)
	for j := 1; j < 16; j++ {
		q[j] = 2.0
	}

	k := make([]float32, n*d)
	v := make([]float32, n*d)
	const needle = 17
	for i := 0; i < n; i++ {
		spike := float32(48.0)
		if i%2 == 1 {
			spike = -48.0
		}
		k[i*d+0] = spike
		for j := 1; j < 16; j++ {
			if i == needle {
				k[i*d+j] = 1.5
			} else {
				k[i*d+j] = -0.5
			}
		}
		if i == needle {
			for j := 0; j < d; j++ {
				v[i*d+j] = 1.0
			}
		}
	}

	ref, err := kvquant.AttentionFP64(q, k, v, n, d)
	if err != nil {
		t.Fatalf("AttentionFP64: %v", err)
	}

	cfg := kvquant.DefaultAttentionConfig(kvquant.NVFP4)
	got, err := kvquant.DecodeAttention(q, k, v, n, d, cfg)
	if err != nil {
		t.Fatalf("DecodeAttention: %v", err)
	}

	rmse := sliceRMSE(got, ref)
	const maxRMSE = 0.10
	if rmse > maxRMSE {
		t.Errorf("DecodeAttention key-outlier RMSE = %.5f (got[0]=%.5f, ref[0]=%.5f), want <= %.5f",
			rmse, got[0], ref[0], maxRMSE)
	}
}

// TestKeySmoothingAndScaleSearch verifies static key smoothing (MeanKeys) and
// block-scale search (Four-Over-Six for NVFP4, adjacent-exponent for MXFP4).
func TestKeySmoothingAndScaleSearch(t *testing.T) {
	// 1. Static key smoothing removes a large constant channel bias cleanly.
	const (
		n = 64
		d = 64
	)
	rng := rand.New(rand.NewSource(99))
	q := make([]float32, d)
	for j := 1; j < d; j++ {
		q[j] = float32(rng.NormFloat64())
	}
	k := make([]float32, n*d)
	v := make([]float32, n*d)
	for i := 0; i < n; i++ {
		k[i*d+0] = 60.0 // static bias in channel 0
		for j := 1; j < d; j++ {
			k[i*d+j] = float32(rng.NormFloat64()) * 0.6
			v[i*d+j] = float32(rng.NormFloat64())
		}
		v[i*d+0] = float32(rng.NormFloat64())
	}

	mean, err := kvquant.MeanKeys(k, n, d)
	if err != nil {
		t.Fatalf("MeanKeys: %v", err)
	}
	if math.Abs(float64(mean[0]-60.0)) > 1e-4 {
		t.Fatalf("mean[0] = %v, want 60", mean[0])
	}

	ref, err := kvquant.AttentionFP64(q, k, v, n, d)
	if err != nil {
		t.Fatalf("AttentionFP64: %v", err)
	}
	cfg := kvquant.DefaultAttentionConfig(kvquant.NVFP4)
	cfg.Hadamard = false
	cfg.KeyMean = mean
	gotSmooth, err := kvquant.DecodeAttention(q, k, v, n, d, cfg)
	if err != nil {
		t.Fatalf("DecodeAttention(smooth): %v", err)
	}
	cfg.KeyMean = nil
	gotRaw, err := kvquant.DecodeAttention(q, k, v, n, d, cfg)
	if err != nil {
		t.Fatalf("DecodeAttention(raw): %v", err)
	}
	rmseSmooth := sliceRMSE(gotSmooth, ref)
	rmseRaw := sliceRMSE(gotRaw, ref)
	if rmseSmooth >= rmseRaw {
		t.Errorf("expected key smoothing to reduce RMSE: smooth=%.5f, raw=%.5f", rmseSmooth, rmseRaw)
	}

	// 2. NVFP4 Four-Over-Six search never increases SSE and strictly improves
	// on blocks where amax/4 gives finer interior precision.
	nvBlock := make([]float32, 16)
	nvBlock[0] = 6.0
	for i := 1; i < 16; i++ {
		nvBlock[i] = 2.6 // with s=1.0 (amax/6): 2.6 -> 3.0 (err 0.4); with s=1.5 (amax/4): 2.6/1.5=1.733 -> 1.5*1.5=2.25 (err 0.35)
	}
	bStd, err := kvquant.QuantizeNVFP4(nvBlock)
	if err != nil {
		t.Fatalf("QuantizeNVFP4: %v", err)
	}
	bSearch, err := kvquant.QuantizeNVFP4Search(nvBlock)
	if err != nil {
		t.Fatalf("QuantizeNVFP4Search: %v", err)
	}
	sseStd := blockSSE(t, nvBlock, bStd)
	sseSearch := blockSSE(t, nvBlock, bSearch)
	if sseSearch > sseStd {
		t.Errorf("NVFP4Search SSE %g > standard SSE %g", sseSearch, sseStd)
	}

	// 3. MXFP4 adjacent-exponent search strictly improves when amax is near 7.9
	// (standard e_ocp clips 7.9 to 6.0; e_ocp+1 maps 7.9 to 8.0 with tiny error).
	mxBlock := make([]float32, 32)
	for i := 0; i < 32; i++ {
		mxBlock[i] = 7.9
	}
	mStd, err := kvquant.QuantizeMXFP4(mxBlock)
	if err != nil {
		t.Fatalf("QuantizeMXFP4: %v", err)
	}
	mSearch, err := kvquant.QuantizeMXFP4Search(mxBlock)
	if err != nil {
		t.Fatalf("QuantizeMXFP4Search: %v", err)
	}
	mSSEStd := blockSSE(t, mxBlock, mStd)
	mSSESearch := blockSSE(t, mxBlock, mSearch)
	if mSSESearch >= mSSEStd {
		t.Errorf("MXFP4Search SSE %g did not beat standard SSE %g on clipping block", mSSESearch, mSSEStd)
	}
}

// TestDecodeAttentionNVFP4AndMXFP4 checks end-to-end decode attention accuracy
// for both NVFP4 and MXFP4 against AttentionFP64 across multiple shapes.
func TestDecodeAttentionNVFP4AndMXFP4(t *testing.T) {
	rng := rand.New(rand.NewSource(1234))
	for _, tc := range []struct {
		name    string
		format  kvquant.Format
		n, d    int
		maxRMSE float64
	}{
		{"NVFP4_64x64", kvquant.NVFP4, 64, 64, 0.05},
		{"NVFP4_128x128", kvquant.NVFP4, 128, 128, 0.05},
		{"MXFP4_64x64", kvquant.MXFP4, 64, 64, 0.08},
		{"MXFP4_128x128", kvquant.MXFP4, 128, 128, 0.08},
	} {
		t.Run(tc.name, func(t *testing.T) {
			q := make([]float32, tc.d)
			k := make([]float32, tc.n*tc.d)
			v := make([]float32, tc.n*tc.d)
			for i := range q {
				q[i] = float32(rng.NormFloat64())
			}
			for i := range k {
				k[i] = float32(rng.NormFloat64())
				v[i] = float32(rng.NormFloat64())
			}
			ref, err := kvquant.AttentionFP64(q, k, v, tc.n, tc.d)
			if err != nil {
				t.Fatalf("AttentionFP64: %v", err)
			}
			cfg := kvquant.DefaultAttentionConfig(tc.format)
			mean, err := kvquant.MeanKeys(k, tc.n, tc.d)
			if err != nil {
				t.Fatalf("MeanKeys: %v", err)
			}
			cfg.KeyMean = mean
			got, err := kvquant.DecodeAttention(q, k, v, tc.n, tc.d, cfg)
			if err != nil {
				t.Fatalf("DecodeAttention: %v", err)
			}
			if rmse := sliceRMSE(got, ref); rmse > tc.maxRMSE {
				t.Errorf("%s RMSE = %.5f, want <= %.5f", tc.name, rmse, tc.maxRMSE)
			}
		})
	}
}

func TestE4M3AndE8M0Codecs(t *testing.T) {
	// E4M3 subnormal floor: 2^-10 rounds to 0x00 (tie to even); just above rounds to 0x01.
	if got := kvquant.EncodeE4M3Scale(1.0 / 1024.0); got != 0x00 {
		t.Errorf("EncodeE4M3Scale(2^-10) = %#02x, want 0x00", got)
	}
	if got := kvquant.EncodeE4M3Scale(math.Nextafter32(1.0/1024.0, 1)); got != 0x01 {
		t.Errorf("EncodeE4M3Scale(nextafter(2^-10)) = %#02x, want 0x01", got)
	}
	// Saturation at 448.
	if got := kvquant.EncodeE4M3Scale(1000.0); got != 0x7E {
		t.Errorf("EncodeE4M3Scale(1000) = %#02x, want 0x7E", got)
	}
	// Round-trip all valid positive E4M3 codes 0..126.
	for code := uint8(0); code < 127; code++ {
		val, err := kvquant.DecodeE4M3Scale(code)
		if err != nil {
			t.Fatalf("DecodeE4M3Scale(%#02x): %v", code, err)
		}
		if got := kvquant.EncodeE4M3Scale(val); got != code {
			t.Errorf("E4M3 round-trip %#02x (val %v): got %#02x", code, val, got)
		}
	}
	// Reject E4M3 NaN and negative scales.
	for _, bad := range []uint8{0x7F, 0xFF, 0x81, 0xFE} {
		if _, err := kvquant.DecodeE4M3Scale(bad); err == nil {
			t.Errorf("DecodeE4M3Scale(%#02x) succeeded, want error", bad)
		}
	}

	// E8M0 round-trip all valid codes 0..254, reject 0xFF (NaN).
	for exp := -127; exp <= 127; exp++ {
		code := kvquant.EncodeE8M0Scale(exp)
		val, err := kvquant.DecodeE8M0Scale(code)
		if err != nil {
			t.Fatalf("DecodeE8M0Scale(%#02x): %v", code, err)
		}
		want := float32(math.Ldexp(1.0, exp))
		if val != want {
			t.Errorf("DecodeE8M0Scale(%#02x) = %v, want %v", code, val, want)
		}
	}
	if _, err := kvquant.DecodeE8M0Scale(0xFF); err == nil {
		t.Errorf("DecodeE8M0Scale(0xFF) succeeded, want error")
	}
}

func TestHadamardOrthogonal(t *testing.T) {
	rng := rand.New(rand.NewSource(17))
	const d = 64
	a := make([]float32, d)
	b := make([]float32, d)
	for i := range a {
		a[i] = float32(rng.NormFloat64())
		b[i] = float32(rng.NormFloat64())
	}
	ha, err := kvquant.Hadamard(a)
	if err != nil {
		t.Fatalf("Hadamard(a): %v", err)
	}
	hb, err := kvquant.Hadamard(b)
	if err != nil {
		t.Fatalf("Hadamard(b): %v", err)
	}
	var dotOrig, dotRot float64
	for i := range a {
		dotOrig += float64(a[i]) * float64(b[i])
		dotRot += float64(ha[i]) * float64(hb[i])
	}
	if math.Abs(dotOrig-dotRot) > 1e-4 {
		t.Errorf("Hadamard did not preserve inner product: orig=%v, rot=%v", dotOrig, dotRot)
	}
	// Involution: H(H(a)) == a.
	hha, err := kvquant.Hadamard(ha)
	if err != nil {
		t.Fatalf("Hadamard(ha): %v", err)
	}
	for i := range a {
		if math.Abs(float64(a[i]-hha[i])) > 1e-5 {
			t.Errorf("H(H(a))[%d] = %v, want %v", i, hha[i], a[i])
		}
	}
}

func TestValidationErrors(t *testing.T) {
	if _, err := kvquant.QuantizeNVFP4(make([]float32, 15)); err == nil {
		t.Error("QuantizeNVFP4(len 15) succeeded, want error")
	}
	if _, err := kvquant.QuantizeMXFP4(make([]float32, 16)); err == nil {
		t.Error("QuantizeMXFP4(len 16) succeeded, want error")
	}
	bad := make([]float32, 16)
	bad[3] = float32(math.NaN())
	if _, err := kvquant.QuantizeNVFP4(bad); err == nil {
		t.Error("QuantizeNVFP4(NaN) succeeded, want error")
	}
	bad[3] = float32(math.Inf(1))
	if _, err := kvquant.QuantizeNVFP4(bad); err == nil {
		t.Error("QuantizeNVFP4(+Inf) succeeded, want error")
	}
	if _, err := kvquant.Hadamard(make([]float32, 12)); err == nil {
		t.Error("Hadamard(12) succeeded, want error")
	}
	negP := make([]float32, 16)
	negP[0] = -0.1
	if _, err := kvquant.QuantizeProbsNVFP4(negP, kvquant.ProbScaleConfig{}); err == nil {
		t.Error("QuantizeProbsNVFP4(negative) succeeded, want error")
	}
	if _, err := kvquant.AttentionFP64(make([]float32, 4), make([]float32, 8), make([]float32, 8), 3, 4); err == nil {
		t.Error("AttentionFP64(bad length) succeeded, want error")
	}
	if _, err := kvquant.DecodeAttention(make([]float32, 16), make([]float32, 16*16), make([]float32, 16*16), 16, 16, kvquant.AttentionConfig{Format: kvquant.Format(99)}); err == nil {
		t.Error("DecodeAttention(unknown format) succeeded, want error")
	}
	if _, err := kvquant.DecodeAttention(make([]float32, 16), make([]float32, 16*16), make([]float32, 16*16), 16, 16, kvquant.AttentionConfig{Format: kvquant.NVFP4, SinkTokens: -1}); err == nil {
		t.Error("DecodeAttention(negative SinkTokens) succeeded, want error")
	}
	if _, err := kvquant.DecodeAttention(make([]float32, 16), make([]float32, 16*16), make([]float32, 16*16), 16, 16, kvquant.AttentionConfig{Format: kvquant.NVFP4, RecentTokens: -1}); err == nil {
		t.Error("DecodeAttention(negative RecentTokens) succeeded, want error")
	}
}

func TestDecodeAttentionHybridWindows(t *testing.T) {
	rng := rand.New(rand.NewSource(2026))
	const d = 64

	// 1. Full hybrid: 16 BF16 sink + 112 NVFP4 (pages [16..128)) + 22 BF16 recent (n=150).
	for _, tc := range []struct {
		name    string
		n       int
		sink    int
		recent  int
		maxRMSE float64
	}{
		{name: "sink_only_short", n: 12, sink: 16, recent: 12, maxRMSE: 0.005},
		{name: "sink_and_recent_only", n: 35, sink: 16, recent: 35, maxRMSE: 0.005},
		{name: "hybrid_150", n: 150, sink: 16, recent: 22, maxRMSE: 0.045},
		{name: "hybrid_page_aligned_128", n: 128, sink: 16, recent: 0, maxRMSE: 0.045},
	} {
		t.Run(tc.name, func(t *testing.T) {
			q := make([]float32, d)
			k := make([]float32, tc.n*d)
			v := make([]float32, tc.n*d)
			for i := range q {
				q[i] = float32(rng.NormFloat64()) * 0.6
			}
			for i := range k {
				k[i] = float32(rng.NormFloat64()) * 0.6
				v[i] = float32(rng.NormFloat64()) * 0.8
			}
			ref, err := kvquant.AttentionFP64(q, k, v, tc.n, d)
			if err != nil {
				t.Fatal(err)
			}
			cfg := kvquant.DefaultAttentionConfig(kvquant.NVFP4)
			cfg.SinkTokens = tc.sink
			cfg.RecentTokens = tc.recent
			got, err := kvquant.DecodeAttention(q, k, v, tc.n, d, cfg)
			if err != nil {
				t.Fatalf("DecodeAttention: %v", err)
			}
			rmse := sliceRMSE(got, ref)
			if rmse > tc.maxRMSE {
				t.Errorf("%s: RMSE vs FP64 = %.5f, want <= %.5f", tc.name, rmse, tc.maxRMSE)
			}
		})
	}
}

func sliceRMSE(got []float32, want []float64) float64 {
	var sum float64
	for i := range got {
		d := float64(got[i]) - want[i]
		sum += d * d
	}
	return math.Sqrt(sum / float64(len(got)))
}

func blockSSE(t *testing.T, orig []float32, b kvquant.Block) float64 {
	t.Helper()
	got, err := b.Dequantize()
	if err != nil {
		t.Fatalf("Dequantize: %v", err)
	}
	var sse float64
	for i := range orig {
		d := float64(got[i]) - float64(orig[i])
		sse += d * d
	}
	return sse
}
