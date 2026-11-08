package main

import (
	"math"
	"strings"
	"testing"
)

func TestRoPEVariantsAndQKRMSNorm(t *testing.T) {
	cuSrc := ArchOpsCUSource()
	for _, kname := range ArchOpsKernelNames() {
		if !strings.Contains(cuSrc, kname) {
			t.Fatalf("ArchOpsCUSource missing kernel entrypoint %q", kname)
		}
	}

	const (
		numTokens  = 2
		numQHeads  = 2
		numKVHeads = 1
		headDim    = 16
	)

	makeTensor := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(i+1) * scale
		}
		return out
	}

	cases := []struct {
		name      string
		cfg       RoPEConfig
		positions []int
		check     func(t *testing.T, cfg RoPEConfig, invFreq []float32, mscale float32, qIn, qOut, kIn, kOut []float32)
	}{
		{
			name: "RoPEStandard_FullDim",
			cfg: RoPEConfig{
				Mode:      RoPEStandard,
				HeadDim:   headDim,
				RotaryDim: headDim,
				Theta:     10000.0,
			},
			positions: []int{0, 5},
			check: func(t *testing.T, cfg RoPEConfig, invFreq []float32, mscale float32, qIn, qOut, kIn, kOut []float32) {
				if len(invFreq) != headDim/2 {
					t.Fatalf("len(invFreq) = %d, want %d", len(invFreq), headDim/2)
				}
				if math.Abs(float64(mscale-1.0)) > 1e-6 {
					t.Fatalf("mscale = %v, want 1.0", mscale)
				}
				// Token 0 sits at position 0: cos(0)=1, sin(0)=0 -> must equal input.
				for i := 0; i < numQHeads*headDim; i++ {
					if math.Abs(float64(qOut[i]-qIn[i])) > 1e-6 {
						t.Fatalf("pos=0 qOut[%d]=%v, want %v", i, qOut[i], qIn[i])
					}
				}
				// Token 1 sits at position 5: Euclidean norm of each 2D pair is preserved.
				t1Base := numQHeads * headDim
				for p := 0; p < headDim/2; p++ {
					inNorm := math.Hypot(float64(qIn[t1Base+2*p]), float64(qIn[t1Base+2*p+1]))
					outNorm := math.Hypot(float64(qOut[t1Base+2*p]), float64(qOut[t1Base+2*p+1]))
					if math.Abs(inNorm-outNorm) > 1e-4 {
						t.Fatalf("pair %d norm changed: in=%v out=%v", p, inNorm, outNorm)
					}
				}
			},
		},
		{
			name: "RoPEPartial_PassThroughTail",
			cfg: RoPEConfig{
				Mode:      RoPEPartial,
				HeadDim:   headDim,
				RotaryDim: 8,
				Theta:     10000.0,
			},
			positions: []int{3, 7},
			check: func(t *testing.T, cfg RoPEConfig, invFreq []float32, mscale float32, qIn, qOut, kIn, kOut []float32) {
				if len(invFreq) != 4 {
					t.Fatalf("len(invFreq) = %d, want 4", len(invFreq))
				}
				for tok := 0; tok < numTokens; tok++ {
					for h := 0; h < numQHeads; h++ {
						base := (tok*numQHeads + h) * headDim
						// [0, RotaryDim) must be rotated (pos > 0).
						if math.Abs(float64(qOut[base]-qIn[base])) < 1e-5 {
							t.Fatalf("tok=%d head=%d expected rotated prefix, got unchanged %v", tok, h, qOut[base])
						}
						// [RotaryDim, HeadDim) must pass through untouched bit-for-bit.
						for d := cfg.RotaryDim; d < headDim; d++ {
							if qOut[base+d] != qIn[base+d] {
								t.Fatalf("tok=%d head=%d tail dim %d mutated: got %v, want %v", tok, h, d, qOut[base+d], qIn[base+d])
							}
						}
					}
				}
			},
		},
		{
			name: "RoPEPiecewiseSmooth_FrequencyInterpolation",
			cfg: RoPEConfig{
				Mode:           RoPEPiecewiseSmooth,
				HeadDim:        headDim,
				RotaryDim:      headDim,
				Theta:          500000.0,
				ScaleFactor:    8.0,
				OrigMaxPos:     64,
				LowFreqFactor:  1.0,
				HighFreqFactor: 4.0,
			},
			positions: []int{1, 11},
			check: func(t *testing.T, cfg RoPEConfig, invFreq []float32, mscale float32, qIn, qOut, kIn, kOut []float32) {
				stdCfg := cfg
				stdCfg.Mode = RoPEStandard
				stdInv, _, err := BuildRoPEInvFreqTable(stdCfg)
				if err != nil {
					t.Fatalf("BuildRoPEInvFreqTable(std): %v", err)
				}
				// Pair 0 has wavelength 2*pi < highFreqWavelen -> unscaled high frequency.
				if math.Abs(float64(invFreq[0]-stdInv[0])) > 1e-6 {
					t.Fatalf("high-freq pair 0: got %v, want %v", invFreq[0], stdInv[0])
				}
				// Lowest-frequency pair has wavelength > lowFreqWavelen -> scaled by 1/ScaleFactor.
				last := len(invFreq) - 1
				wantLow := stdInv[last] / float32(cfg.ScaleFactor)
				if math.Abs(float64(invFreq[last]-wantLow)) > 1e-6 {
					t.Fatalf("low-freq pair %d: got %v, want %v", last, invFreq[last], wantLow)
				}
			},
		},
		{
			name: "RoPEYaRN_WithMScaleAndQKRMSNorm",
			cfg: RoPEConfig{
				Mode:         RoPEYaRN,
				HeadDim:      headDim,
				RotaryDim:    headDim,
				Theta:        10000.0,
				ScaleFactor:  16.0,
				OrigMaxPos:   4096,
				BetaFast:     32.0,
				BetaSlow:     1.0,
				MScaleAllDim: 1.0,
				ApplyQKNorm:  true,
				RMSEps:       1e-6,
			},
			positions: []int{2, 9},
			check: func(t *testing.T, cfg RoPEConfig, invFreq []float32, mscale float32, qIn, qOut, kIn, kOut []float32) {
				wantMScale := float32(0.1*math.Log(16.0) + 1.0)
				if math.Abs(float64(mscale-wantMScale)) > 1e-6 {
					t.Fatalf("YaRN mscale = %v, want %v", mscale, wantMScale)
				}
				// After RMSNorm (unit weights) + RoPE rotation with mscale, mean squared magnitude of head equals mscale^2.
				var sumSq float64
				for d := 0; d < headDim; d++ {
					v := float64(qOut[d])
					sumSq += v * v
				}
				meanSq := sumSq / float64(headDim)
				wantMeanSq := float64(mscale * mscale)
				if math.Abs(meanSq-wantMeanSq) > 1e-3 {
					t.Fatalf("RMSNorm+YaRN meanSq = %v, want %v", meanSq, wantMeanSq)
				}
			},
		},
		{
			name: "RoPENone_NoPEWithQKRMSNorm",
			cfg: RoPEConfig{
				Mode:        RoPENone,
				HeadDim:     headDim,
				ApplyQKNorm: true,
				RMSEps:      1e-6,
			},
			positions: []int{10, 20},
			check: func(t *testing.T, cfg RoPEConfig, invFreq []float32, mscale float32, qIn, qOut, kIn, kOut []float32) {
				if len(invFreq) != 0 {
					t.Fatalf("RoPENone expected empty invFreq, got %d", len(invFreq))
				}
				// Verify RMSNorm was applied without rotation: qOut is positively collinear with qIn per head.
				var dot, normIn, normOut float64
				for d := 0; d < headDim; d++ {
					a := float64(qIn[d])
					b := float64(qOut[d])
					dot += a * b
					normIn += a * a
					normOut += b * b
				}
				cosSim := dot / (math.Sqrt(normIn) * math.Sqrt(normOut))
				if math.Abs(cosSim-1.0) > 1e-6 {
					t.Fatalf("RoPENone+QKRMSNorm cosine similarity = %v, want 1.0", cosSim)
				}
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			invFreq, mscale, err := BuildRoPEInvFreqTable(tc.cfg)
			if err != nil {
				t.Fatalf("BuildRoPEInvFreqTable: %v", err)
			}
			qIn := makeTensor(numTokens*numQHeads*headDim, 0.125)
			kIn := makeTensor(numTokens*numKVHeads*headDim, 0.25)
			qOut := append([]float32(nil), qIn...)
			kOut := append([]float32(nil), kIn...)
			qNormW := make([]float32, headDim)
			kNormW := make([]float32, headDim)
			for i := 0; i < headDim; i++ {
				qNormW[i] = 1.0
				kNormW[i] = 1.0
			}

			fault, err := ApplyQKRMSNormAndRoPEHost(
				qOut, kOut, qNormW, kNormW, tc.positions,
				numTokens, numQHeads, numKVHeads, tc.cfg,
			)
			if err != nil || fault != ArchFaultNone {
				t.Fatalf("ApplyQKRMSNormAndRoPEHost: fault=%v err=%v", fault, err)
			}
			tc.check(t, tc.cfg, invFreq, mscale, qIn, qOut, kIn, kOut)
		})
	}

	// Verify NaN fault detection.
	badQ := makeTensor(numTokens*numQHeads*headDim, 0.1)
	badK := makeTensor(numTokens*numKVHeads*headDim, 0.1)
	badQ[3] = float32(math.NaN())
	fault, err := ApplyQKRMSNormAndRoPEHost(
		badQ, badK, nil, nil, nil,
		numTokens, numQHeads, numKVHeads,
		RoPEConfig{Mode: RoPEStandard, HeadDim: headDim, Theta: 10000.0, ApplyQKNorm: true},
	)
	if err == nil || fault != ArchFaultNaNInf {
		t.Fatalf("expected ArchFaultNaNInf on NaN Q input, got fault=%v err=%v", fault, err)
	}
}

func TestUniversalMoERouterVariants(t *testing.T) {
	t.Run("SoftmaxTopK", func(t *testing.T) {
		cfg := RouterConfig{
			Mode:       RouterSoftmaxTopK,
			NumExperts: 8,
			TopK:       2,
			Score:      ScoreSoftmax,
			NumGroups:  1,
			TopKGroup:  1,
			RouteNorm:  true,
			RouteScale: 1.5,
		}
		logits := []float32{
			0.1, 2.5, -1.0, 1.8, 0.4, -0.5, 0.9, 0.2,
		}
		idx, weights, fault, err := RouteTokensUniversalHost(logits, 1, cfg)
		if err != nil || fault != ArchFaultNone {
			t.Fatalf("RouteTokensUniversalHost: fault=%v err=%v", fault, err)
		}
		if idx[0] != 1 || idx[1] != 3 {
			t.Fatalf("top indices = %v, want [1 3]", idx)
		}
		sumW := weights[0] + weights[1]
		if math.Abs(float64(sumW-cfg.RouteScale)) > 1e-5 {
			t.Fatalf("normalized scaled weight sum = %v, want %v", sumW, cfg.RouteScale)
		}
	})

	t.Run("SigmoidWithExpertBias_SelectionVsUnbiasedWeights", func(t *testing.T) {
		// Expert 0 has higher raw logit (2.0 -> sigmoid ≈ 0.8808),
		// Expert 3 has lower raw logit (0.0 -> sigmoid = 0.5000) but a large +0.60 selection bias
		// (0.5000 + 0.60 = 1.1000 > 0.8808), so Expert 3 is selected #1 and Expert 0 is #2.
		// Crucially, the returned weights must use the UNBIASED sigmoid scores (0.5000 and 0.8808)!
		bias := []float32{0.0, 0.0, 0.0, 0.60, 0.0, 0.0, 0.0, 0.0}
		cfg := RouterConfig{
			Mode:       RouterSigmoidBiasTopK,
			NumExperts: 8,
			TopK:       2,
			Score:      ScoreSigmoid,
			NumGroups:  1,
			TopKGroup:  1,
			RouteNorm:  false,
			RouteScale: 1.0,
			ExpertBias: bias,
		}
		logits := []float32{
			2.0, -3.0, -3.0, 0.0, -3.0, -3.0, -3.0, -3.0,
		}
		idx, weights, fault, err := RouteTokensUniversalHost(logits, 1, cfg)
		if err != nil || fault != ArchFaultNone {
			t.Fatalf("RouteTokensUniversalHost: fault=%v err=%v", fault, err)
		}
		if idx[0] != 3 || idx[1] != 0 {
			t.Fatalf("biased selection order = %v, want [3 0]", idx)
		}
		wantW0 := float32(0.5)
		wantW1 := float32(1.0 / (1.0 + math.Exp(-2.0)))
		if math.Abs(float64(weights[0]-wantW0)) > 1e-6 {
			t.Fatalf("weights[0] = %v, want unbiased sigmoid %v (not biased %v)", weights[0], wantW0, wantW0+0.60)
		}
		if math.Abs(float64(weights[1]-wantW1)) > 1e-6 {
			t.Fatalf("weights[1] = %v, want unbiased sigmoid %v", weights[1], wantW1)
		}
	})

	t.Run("GroupLimitedTopK_E64_G8_TopKGroup3_K6", func(t *testing.T) {
		const (
			E         = 64
			G         = 8
			topKGroup = 3
			K         = 6
		)
		logits := make([]float32, E)
		for e := range logits {
			logits[e] = -4.0
		}
		// Make groups 1, 4, and 6 the top-3 groups (by sum of top-2 scores in each group of 8):
		// Group 1 (experts 8..15): two strong experts (8, 9) -> sigmoid(4)+sigmoid(4) ≈ 1.964
		logits[8] = 4.0
		logits[9] = 4.0
		logits[10] = 1.5
		// Group 4 (experts 32..39): two strong experts (32, 33) -> sigmoid(3.5)+sigmoid(3.5) ≈ 1.941
		logits[32] = 3.5
		logits[33] = 3.5
		logits[34] = 1.2
		// Group 6 (experts 48..55): two strong experts (48, 49) -> sigmoid(3.0)+sigmoid(3.0) ≈ 1.905
		logits[48] = 3.0
		logits[49] = 3.0
		// Group 0 (experts 0..7): give expert 0 a very high single logit (4.5 -> sigmoid ≈ 0.989),
		// while all other experts in Group 0 stay at -4.0 (sigmoid ≈ 0.018).
		// Group 0's top-2 sum is ~1.007, which loses to Groups 1, 4, and 6!
		// Therefore expert 0 MUST be masked out by group-limited routing.
		logits[0] = 4.5

		cfg := RouterConfig{
			Mode:       RouterGroupLimitedTopK,
			NumExperts: E,
			TopK:       K,
			Score:      ScoreSigmoid,
			NumGroups:  G,
			TopKGroup:  topKGroup,
			RouteNorm:  true,
			RouteScale: 2.5,
		}
		idx, weights, fault, err := RouteTokensUniversalHost(logits, 1, cfg)
		if err != nil || fault != ArchFaultNone {
			t.Fatalf("RouteTokensUniversalHost: fault=%v err=%v", fault, err)
		}
		if len(idx) != K || len(weights) != K {
			t.Fatalf("len(idx)=%d len(weights)=%d, want %d", len(idx), len(weights), K)
		}

		allowedGroups := map[int]bool{1: true, 4: true, 6: true}
		var sumW float32
		for k := 0; k < K; k++ {
			expID := int(idx[k])
			if expID == 0 {
				t.Fatalf("expert 0 from non-selected group 0 was not masked out: %v", idx)
			}
			grp := expID / (E / G)
			if !allowedGroups[grp] {
				t.Fatalf("selected expert %d belongs to masked group %d (selected=%v)", expID, grp, idx)
			}
			sumW += weights[k]
		}
		if math.Abs(float64(sumW-cfg.RouteScale)) > 1e-5 {
			t.Fatalf("normalized weight sum = %v, want %v", sumW, cfg.RouteScale)
		}
	})

	t.Run("FaultDetection_NaNInf", func(t *testing.T) {
		cfg := RouterConfig{
			Mode:       RouterSoftmaxTopK,
			NumExperts: 8,
			TopK:       2,
			Score:      ScoreSoftmax,
		}
		logits := []float32{0.1, float32(math.Inf(1)), 0.2, 0.3, 0.4, 0.5, 0.6, 0.7}
		_, _, fault, err := RouteTokensUniversalHost(logits, 1, cfg)
		if err == nil || fault != ArchFaultNaNInf {
			t.Fatalf("expected ArchFaultNaNInf, got fault=%v err=%v", fault, err)
		}
	})
}

func TestGatedAttentionAndLatentKVMLA(t *testing.T) {
	t.Run("GatedAttentionOutputModulation", func(t *testing.T) {
		// Verify structural attention mode constants are distinct and non-empty.
		modes := []AttnMode{AttnGQAStandard, AttnGQAGatedQKNorm, AttnLatentCompressedKV}
		for _, m := range modes {
			if m == "" {
				t.Fatalf("empty AttnMode constant")
			}
		}

		attnOut := []float32{2.0, -1.5, 0.5, 4.0}
		gate := []float32{0.0, 2.0, -2.0, 10.0}
		got, fault, err := ApplyGatedAttentionHost(attnOut, gate)
		if err != nil || fault != ArchFaultNone {
			t.Fatalf("ApplyGatedAttentionHost: fault=%v err=%v", fault, err)
		}
		for i := range got {
			want := attnOut[i] * float32(1.0/(1.0+math.Exp(-float64(gate[i]))))
			if math.Abs(float64(got[i]-want)) > 1e-6 {
				t.Fatalf("got[%d] = %v, want %v", i, got[i], want)
			}
		}
	})

	t.Run("LatentKV_MLAProjectionAndFootprintReduction", func(t *testing.T) {
		cfg := MLAConfig{
			NumHeads:      16,
			NumKVHeadsGQA: 8,
			KVLoRARank:    512,
			QKNopeHeadDim: 128,
			QKRoPEHeadDim: 64,
			VHeadDim:      128,
			RMSEps:        1e-6,
			RoPE: RoPEConfig{
				Mode:      RoPEStandard,
				HeadDim:   64,
				RotaryDim: 64,
				Theta:     10000.0,
			},
		}

		fp, err := cfg.CompareKVCacheFootprint(60, 32768, 2)
		if err != nil {
			t.Fatalf("CompareKVCacheFootprint: %v", err)
		}
		// Standard GQA (8 KV heads * (192 K + 128 V) = 2560 elems/token) vs
		// Latent MLA (512 c_kv + 64 k_pe = 576 elems/token) -> 77.5% KV reduction!
		if fp.ReductionFraction < 0.70 || fp.ReductionFraction > 0.90 {
			t.Fatalf("ReductionFraction = %.4f, want in [0.70, 0.90] (std=%d latent=%d)",
				fp.ReductionFraction, fp.StandardKVBytesPerToken, fp.LatentKVBytesPerToken)
		}

		// Test numerical accuracy of ProjectLatentKVHost on a small synthetic configuration.
		smallCfg := MLAConfig{
			NumHeads:      2,
			KVLoRARank:    4,
			QKNopeHeadDim: 3,
			QKRoPEHeadDim: 4,
			VHeadDim:      2,
			RMSEps:        1e-6,
			RoPE: RoPEConfig{
				Mode:      RoPEStandard,
				HeadDim:   4,
				RotaryDim: 4,
				Theta:     10000.0,
			},
		}
		cKV := []float32{1.0, 1.0, 1.0, 1.0} // RMS is 1.0 -> normalized cKV is [1, 1, 1, 1]
		kPE := []float32{2.0, 3.0, 4.0, 5.0}
		headProjRows := smallCfg.QKNopeHeadDim + smallCfg.VHeadDim // 5
		wUKV := make([]float32, smallCfg.NumHeads*headProjRows*smallCfg.KVLoRARank)
		for i := range wUKV {
			wUKV[i] = 0.25 // dot with [1,1,1,1] yields 1.0 for every nope/v output channel
		}

		kOut, vOut, fault, err := ProjectLatentKVHost(cKV, kPE, nil, wUKV, []int{0}, 1, smallCfg)
		if err != nil || fault != ArchFaultNone {
			t.Fatalf("ProjectLatentKVHost: fault=%v err=%v", fault, err)
		}
		fullKDim := smallCfg.QKNopeHeadDim + smallCfg.QKRoPEHeadDim // 7
		if len(kOut) != smallCfg.NumHeads*fullKDim {
			t.Fatalf("len(kOut) = %d, want %d", len(kOut), smallCfg.NumHeads*fullKDim)
		}
		if len(vOut) != smallCfg.NumHeads*smallCfg.VHeadDim {
			t.Fatalf("len(vOut) = %d, want %d", len(vOut), smallCfg.NumHeads*smallCfg.VHeadDim)
		}
		for h := 0; h < smallCfg.NumHeads; h++ {
			hk := kOut[h*fullKDim : (h+1)*fullKDim]
			hv := vOut[h*smallCfg.VHeadDim : (h+1)*smallCfg.VHeadDim]
			for d := 0; d < smallCfg.QKNopeHeadDim; d++ {
				if math.Abs(float64(hk[d]-1.0)) > 1e-5 {
					t.Fatalf("head %d k_nope[%d] = %v, want 1.0", h, d, hk[d])
				}
			}
			// At position 0, RoPE angle is 0 -> k_pe is copied unchanged into the RoPE suffix.
			for d := 0; d < smallCfg.QKRoPEHeadDim; d++ {
				if math.Abs(float64(hk[smallCfg.QKNopeHeadDim+d]-kPE[d])) > 1e-5 {
					t.Fatalf("head %d k_rope[%d] = %v, want %v", h, d, hk[smallCfg.QKNopeHeadDim+d], kPE[d])
				}
			}
			for d := 0; d < smallCfg.VHeadDim; d++ {
				if math.Abs(float64(hv[d]-1.0)) > 1e-5 {
					t.Fatalf("head %d v[%d] = %v, want 1.0", h, d, hv[d])
				}
			}
		}
	})
}
