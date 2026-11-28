package kernelfuzz

import (
	"encoding/json"
	"math"
	"testing"
)

func TestExact4OrderClassesDistinctFingerprints(t *testing.T) {
	suite := DefaultOrderProbeSuite()
	exact4 := []string{
		"flashinfer_rmsnorm",
		"torch_topk_sum",
		"bitonic_tie",
		"fa4_block128_softmax",
	}

	fps := make(map[string]OrderFingerprint, len(exact4))
	digests := make(map[string]string, len(exact4))
	for _, name := range exact4 {
		prof, ok := BuiltinOrderProfile(name)
		if !ok {
			t.Fatalf("missing builtin profile %q", name)
		}
		fp := FingerprintOrder(prof.Name, prof.OrderClass, suite, prof.Reduce, prof.Tie)
		if fp.Digest == "" {
			t.Fatalf("profile %q produced empty digest", name)
		}
		if prev, dup := digests[fp.Digest]; dup {
			t.Errorf("exact4 profiles %q and %q collided on digest %s", prev, name, fp.Digest)
		}
		digests[fp.Digest] = name
		fps[name] = fp

		// Self-verification must PASS with 0 ULP.
		diff := VerifyOrderMatch(fp, fp, VerifyOptions{Mode: VerifyExact, MaxULP: 0})
		if !diff.Match {
			t.Errorf("self-match failed for %q: %+v", name, diff)
		}
	}

	// Every pair of distinct exact4 classes must fail VerifyOrderMatch loudly.
	for i := 0; i < len(exact4); i++ {
		for j := i + 1; j < len(exact4); j++ {
			a, b := exact4[i], exact4[j]
			diff := VerifyOrderMatch(fps[a], fps[b], VerifyOptions{Mode: VerifyExact, MaxULP: 0})
			if diff.Match {
				t.Errorf("expected mismatch between %q and %q, got Match=true", a, b)
			}
			if len(diff.ReductionDiffs) == 0 && len(diff.TieDiffs) == 0 {
				t.Errorf("mismatch between %q and %q reported no diffs", a, b)
			}
		}
	}
}

func TestReductionTreeSeparations(t *testing.T) {
	suite := DefaultOrderProbeSuite()
	trees := []string{"left_to_right", "pairwise", "warp_xor32", "block128", "kahan", "fp64"}
	digests := make(map[string]string, len(trees))
	for _, name := range trees {
		prof, ok := BuiltinOrderProfile(name)
		if !ok {
			t.Fatalf("missing profile %q", name)
		}
		fp := FingerprintOrder(prof.Name, prof.OrderClass, suite, prof.Reduce, nil)
		if prev, dup := digests[fp.Digest]; dup {
			t.Errorf("reduction trees %q and %q collided on digest %s", prev, name, fp.Digest)
		}
		digests[fp.Digest] = name
	}
}

func TestCancelProbesExactValues(t *testing.T) {
	p25 := probeCancelPair25F32()
	if got := ReduceLeftToRight(p25.Values, p25.DType); got != 1.0 {
		t.Errorf("cancel_pair_2p25_f32 left_to_right = %g, want 1", got)
	}
	if got := ReducePairwise(p25.Values, p25.DType); got != 0.0 {
		t.Errorf("cancel_pair_2p25_f32 pairwise = %g, want 0", got)
	}
	if got := ReduceKahan(p25.Values); got != 1.0 {
		t.Errorf("cancel_pair_2p25_f32 kahan = %g, want 1", got)
	}
	if got := ReduceFP64(p25.Values); got != 2.0 {
		t.Errorf("cancel_pair_2p25_f32 fp64 = %g, want 2", got)
	}

	pBF16 := probeCancelBF16()
	lrBF16 := ReduceLeftToRight(pBF16.Values, pBF16.DType)
	pwBF16 := ReducePairwise(pBF16.Values, pBF16.DType)
	fp64BF16 := ReduceFP64(pBF16.Values)
	if lrBF16 == pwBF16 || lrBF16 == fp64BF16 || pwBF16 == fp64BF16 {
		t.Errorf("cancel_bf16 failed to separate orders: lr=%g pw=%g fp64=%g", lrBF16, pwBF16, fp64BF16)
	}
}

func TestExact4TargetedContrasts(t *testing.T) {
	suite := DefaultOrderProbeSuite()

	tests := []struct {
		name          string
		refReduce     ReductionFunc
		candReduce    ReductionFunc
		refTie        TieFunc
		candTie       TieFunc
		wantProbe     string
		wantIsTieDiff bool
	}{
		{
			name: "flashinfer_rmsnorm_vs_naive",
			refReduce: func(p ReductionProbe) []float32 {
				if p.Kind != "rmsnorm" {
					return []float32{0}
				}
				return RMSNormFlashInfer(p.Values, p.Eps)
			},
			candReduce: func(p ReductionProbe) []float32 {
				if p.Kind != "rmsnorm" {
					return []float32{0}
				}
				return RMSNormNaive(p.Values, p.Eps)
			},
			wantProbe: "rmsnorm_flashinfer_f32",
		},
		{
			name: "torch_topk_sum_vs_index_order",
			refReduce: func(p ReductionProbe) []float32 {
				if p.Kind != "topk_sum" {
					return []float32{0}
				}
				return []float32{TopKSumTorchOrder(p.Values, p.TopK)}
			},
			candReduce: func(p ReductionProbe) []float32 {
				if p.Kind != "topk_sum" {
					return []float32{0}
				}
				return []float32{TopKSumIndexOrder(p.Values, p.TopK)}
			},
			wantProbe: "topk_sum_f32",
		},
		{
			name: "fa4_block128_softmax_vs_naive",
			refReduce: func(p ReductionProbe) []float32 {
				if p.Kind != "softmax" {
					return []float32{0}
				}
				return SoftmaxOnlineBlocked(p.Values, 128)
			},
			candReduce: func(p ReductionProbe) []float32 {
				if p.Kind != "softmax" {
					return []float32{0}
				}
				return SoftmaxNaive(p.Values)
			},
			wantProbe: "softmax_block128_f32",
		},
		{
			name: "fa4_block128_softmax_vs_block64",
			refReduce: func(p ReductionProbe) []float32 {
				if p.Kind != "softmax" {
					return []float32{0}
				}
				return SoftmaxOnlineBlocked(p.Values, 128)
			},
			candReduce: func(p ReductionProbe) []float32 {
				if p.Kind != "softmax" {
					return []float32{0}
				}
				return SoftmaxOnlineBlocked(p.Values, 64)
			},
			wantProbe: "softmax_block128_f32",
		},
		{
			name:          "bitonic_tie_vs_stable_asc",
			refTie:        func(p TieProbe) []int { return TieOrderBitonic(p.Scores, p.K) },
			candTie:       func(p TieProbe) []int { return TieOrderStableAsc(p.Scores, p.K) },
			wantProbe:     "multi_cluster_tie_16",
			wantIsTieDiff: true,
		},
		{
			name:          "bitonic_tie_vs_index_desc",
			refTie:        func(p TieProbe) []int { return TieOrderBitonic(p.Scores, p.K) },
			candTie:       func(p TieProbe) []int { return TieOrderIndexDesc(p.Scores, p.K) },
			wantProbe:     "uniform_tie_8_k8",
			wantIsTieDiff: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ref := FingerprintOrder("ref_"+tc.name, "", suite, tc.refReduce, tc.refTie)
			cand := FingerprintOrder("cand_"+tc.name, "", suite, tc.candReduce, tc.candTie)
			diff := VerifyOrderMatch(ref, cand, VerifyOptions{Mode: VerifyExact, MaxULP: 0})
			if diff.Match {
				t.Fatalf("expected mismatch for %s, got PASS", tc.name)
			}
			if tc.wantIsTieDiff {
				found := false
				for _, td := range diff.TieDiffs {
					if td.Probe == tc.wantProbe {
						found = true
						if td.Position < 0 || len(td.Cluster) == 0 {
							t.Errorf("tie diff missing position/cluster: %+v", td)
						}
					}
				}
				if !found {
					t.Errorf("expected tie diff on %q, got %+v", tc.wantProbe, diff.TieDiffs)
				}
			} else {
				found := false
				for _, rd := range diff.ReductionDiffs {
					if rd.Probe == tc.wantProbe {
						found = true
						if rd.Index < 0 || rd.ULP == 0 {
							t.Errorf("reduction diff missing index/ULP: %+v", rd)
						}
					}
				}
				if !found {
					t.Errorf("expected reduction diff on %q, got %+v", tc.wantProbe, diff.ReductionDiffs)
				}
			}
		})
	}
}

func TestVerifySetInvariantTieMode(t *testing.T) {
	suite := DefaultOrderProbeSuite()
	refBitonic := FingerprintOrder("bitonic", "exact4_bitonic_tie", suite, nil,
		func(p TieProbe) []int { return TieOrderBitonic(p.Scores, p.K) })
	candStable := FingerprintOrder("stable_asc", "stable_asc", suite, nil,
		func(p TieProbe) []int { return TieOrderStableAsc(p.Scores, p.K) })
	candDesc := FingerprintOrder("index_desc", "index_desc", suite, nil,
		func(p TieProbe) []int { return TieOrderIndexDesc(p.Scores, p.K) })

	// Exact mode must FAIL.
	if diff := VerifyOrderMatch(refBitonic, candStable, VerifyOptions{Mode: VerifyExact}); diff.Match {
		t.Fatalf("expected exact mismatch between bitonic and stable_asc")
	}
	// Set-invariant mode must PASS for valid permutations within tie clusters.
	if diff := VerifyOrderMatch(refBitonic, candStable, VerifyOptions{Mode: VerifySetInvariant}); !diff.Match {
		t.Fatalf("expected set-invariant PASS between bitonic and stable_asc, got %+v", diff)
	}
	if diff := VerifyOrderMatch(refBitonic, candDesc, VerifyOptions{Mode: VerifySetInvariant}); !diff.Match {
		t.Fatalf("expected set-invariant PASS between bitonic and index_desc, got %+v", diff)
	}

	// Corrupt a candidate with a duplicate index: set-invariant must still FAIL.
	badDup := FingerprintOrder("bad_dup", "", suite, nil, func(p TieProbe) []int {
		out := make([]int, p.K)
		for i := range out {
			out[i] = 0
		}
		return out
	})
	if diff := VerifyOrderMatch(refBitonic, badDup, VerifyOptions{Mode: VerifySetInvariant}); diff.Match {
		t.Fatalf("expected set-invariant FAIL on duplicate index")
	}
}

func TestULPDiffAndJSONRoundTrip(t *testing.T) {
	if ulp, ok := ULPDiffFloat32(1.0, 1.0); !ok || ulp != 0 {
		t.Errorf("ULPDiffFloat32(1,1) = (%d,%v), want (0,true)", ulp, ok)
	}
	next := math.Nextafter32(1.0, 2.0)
	if ulp, ok := ULPDiffFloat32(1.0, next); !ok || ulp != 1 {
		t.Errorf("ULPDiffFloat32(1,nextafter) = (%d,%v), want (1,true)", ulp, ok)
	}
	if _, ok := ULPDiffFloat32(float32(math.NaN()), 1.0); ok {
		t.Errorf("ULPDiffFloat32(NaN,1) should not be comparable")
	}

	suite := DefaultOrderProbeSuite()
	prof, _ := BuiltinOrderProfile("fa4_block128_softmax")
	fp := FingerprintOrder(prof.Name, prof.OrderClass, suite, prof.Reduce, prof.Tie)
	raw, err := json.Marshal(fp)
	if err != nil {
		t.Fatalf("marshal fingerprint: %v", err)
	}
	var decoded OrderFingerprint
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("unmarshal fingerprint: %v", err)
	}
	diff := VerifyOrderMatch(fp, decoded, VerifyOptions{Mode: VerifyExact})
	if !diff.Match {
		t.Fatalf("JSON roundtrip fingerprint mismatch: %+v", diff)
	}
}
