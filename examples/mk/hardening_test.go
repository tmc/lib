package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// Structural model archetype identifiers (model-agnostic, zero family names).
const (
	ArchetypeDenseGQA2Norm                = "ArchetypeDenseGQA2Norm"
	ArchetypeHybridSlidingMoESigmoid4Norm = "ArchetypeHybridSlidingMoESigmoid4Norm"
	ArchetypeSoftmaxMoETopK               = "ArchetypeSoftmaxMoETopK"
	ArchetypeGroupLimitedMoESharedExpert  = "ArchetypeGroupLimitedMoESharedExpert"
	ArchetypeTiedEmbedSmallDrafter        = "ArchetypeTiedEmbedSmallDrafter"
	ArchetypeMXFP8BlockScaledEP4          = "ArchetypeMXFP8BlockScaledEP4"
	ArchetypeLongContextHybridRing        = "ArchetypeLongContextHybridRing"
)

type archetypeCase struct {
	name       string
	epDegree   int
	prefillLen int
	draftK     int
	build      func() *Topology
}

func multiArchitectureMatrixCases() []archetypeCase {
	return []archetypeCase{
		{
			name:       ArchetypeDenseGQA2Norm,
			epDegree:   1,
			prefillLen: 32,
			draftK:     3,
			build: func() *Topology {
				t := &Topology{
					HiddenSize:        128,
					IntermediateSize:  512,
					NumLayers:         4,
					NumAttentionHeads: 8,
					NumKeyValueHeads:  2,
					HeadDim:           16,
					VocabSize:         256,
					MaxSeqLen:         512,
					RopeTheta:         10000.0,
					NormEps:           1e-5,
					DType:             DTypeBF16,
					Activation:        ActSiLU,
				}
				t.PopulateLayers()
				return t
			},
		},
		{
			name:       ArchetypeHybridSlidingMoESigmoid4Norm,
			epDegree:   2,
			prefillLen: 48,
			draftK:     4,
			build: func() *Topology {
				t := &Topology{
					HiddenSize:        128,
					IntermediateSize:  512,
					NumLayers:         4,
					NumAttentionHeads: 8,
					NumKeyValueHeads:  2,
					HeadDim:           16,
					VocabSize:         256,
					MaxSeqLen:         512,
					RopeTheta:         50000.0,
					NormEps:           1e-5,
					DType:             DTypeBF16,
					Activation:        ActSiLU,
					SlidingWindow:     32,
					GlobalAttnEveryN:  4, // 3:1 sliding to full attention ratio
					MoE: &MoESpec{
						NumExperts:       8,
						TopK:             2,
						NumSharedExperts: 1,
						ExpertInterSize:  128,
						NumDensePrefix:   1,
						Score:            ScoreSigmoid,
						RouteNorm:        true,
						RouteScale:       2.5,
					},
				}
				t.PopulateLayers()
				return t
			},
		},
		{
			name:       ArchetypeSoftmaxMoETopK,
			epDegree:   4,
			prefillLen: 32,
			draftK:     3,
			build: func() *Topology {
				t := &Topology{
					HiddenSize:        128,
					IntermediateSize:  512,
					NumLayers:         4,
					NumAttentionHeads: 8,
					NumKeyValueHeads:  2,
					HeadDim:           16,
					VocabSize:         256,
					MaxSeqLen:         512,
					RopeTheta:         10000.0,
					NormEps:           1e-5,
					DType:             DTypeBF16,
					Activation:        ActSiLU,
					MoE: &MoESpec{
						NumExperts:       16,
						TopK:             4,
						NumSharedExperts: 1,
						ExpertInterSize:  128,
						NumDensePrefix:   0,
						Score:            ScoreSoftmax,
						RouteNorm:        false,
						RouteScale:       1.0,
					},
				}
				t.PopulateLayers()
				return t
			},
		},
		{
			name:       ArchetypeTiedEmbedSmallDrafter,
			epDegree:   1,
			prefillLen: 32,
			draftK:     3,
			build: func() *Topology {
				t := &Topology{
					HiddenSize:        128,
					IntermediateSize:  512,
					NumLayers:         4,
					NumAttentionHeads: 8,
					NumKeyValueHeads:  2,
					HeadDim:           16,
					VocabSize:         256,
					MaxSeqLen:         512,
					RopeTheta:         10000.0,
					NormEps:           1e-5,
					DType:             DTypeBF16,
					Activation:        ActSiLU,
					TieWordEmbeddings: true,
					Draft: &DraftSpec{
						NumDraftTokens: 3,
						TapLayers:      []int{1, 2, 3},
						HiddenSize:     128,
						NumLayers:      1,
					},
				}
				t.PopulateLayers()
				return t
			},
		},
		{
			name:       ArchetypeMXFP8BlockScaledEP4,
			epDegree:   4,
			prefillLen: 32,
			draftK:     3,
			build: func() *Topology {
				t := &Topology{
					HiddenSize:        128,
					IntermediateSize:  512,
					NumLayers:         4,
					NumAttentionHeads: 8,
					NumKeyValueHeads:  2,
					HeadDim:           16,
					VocabSize:         256,
					MaxSeqLen:         512,
					RopeTheta:         10000.0,
					NormEps:           1e-5,
					DType:             DTypeMXFP8,
					Activation:        ActSiLU,
					MoE: &MoESpec{
						NumExperts:       16,
						TopK:             2,
						NumSharedExperts: 1,
						ExpertInterSize:  128,
						NumDensePrefix:   1,
						Score:            ScoreSigmoid,
						RouteNorm:        true,
						RouteScale:       1.0,
					},
					Quant: &QuantSpec{
						Method:      "mxfp8",
						BlockSize:   32,
						DataFormat:  "e4m3",
						ScaleFormat: "ue8m0",
					},
				}
				t.PopulateLayers()
				return t
			},
		},
		{
			name:       ArchetypeLongContextHybridRing,
			epDegree:   1,
			prefillLen: 80, // > 4 * W (W = 16)
			draftK:     4,
			build: func() *Topology {
				t := &Topology{
					HiddenSize:        128,
					IntermediateSize:  512,
					NumLayers:         4,
					NumAttentionHeads: 8,
					NumKeyValueHeads:  2,
					HeadDim:           16,
					VocabSize:         256,
					MaxSeqLen:         512,
					RopeTheta:         10000.0,
					NormEps:           1e-5,
					DType:             DTypeBF16,
					Activation:        ActSiLU,
					SlidingWindow:     16,
					GlobalAttnEveryN:  2,
					Draft: &DraftSpec{
						NumDraftTokens: 4,
						TapLayers:      []int{1, 2, 3},
						HiddenSize:     128,
						NumLayers:      1,
					},
				}
				t.PopulateLayers()
				return t
			},
		},
	}
}

func TestMultiArchitectureMatrixEndToEnd(t *testing.T) {
	cases := multiArchitectureMatrixCases()
	if len(cases) != 6 {
		t.Fatalf("expected 6 structural archetypes, got %d", len(cases))
	}

	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			topo := tc.build()
			if err := topo.Validate(); err != nil {
				t.Fatalf("Validate() failed: %v", err)
			}

			// Round-trip through JSON serialization and ParseTopologyJSON.
			rawJSON, err := json.Marshal(topo)
			if err != nil {
				t.Fatalf("json.Marshal(topo) failed: %v", err)
			}
			parsedTopo, err := ParseTopologyJSON(bytes.NewReader(rawJSON))
			if err != nil {
				t.Fatalf("ParseTopologyJSON failed: %v", err)
			}
			if err := parsedTopo.Validate(); err != nil {
				t.Fatalf("parsedTopo.Validate() failed: %v", err)
			}

			// 1. ExpectedTensors across all EP ranks & EstimateFootprint verification.
			for rank := 0; rank < tc.epDegree; rank++ {
				tensors, err := topo.ExpectedTensors(rank, tc.epDegree)
				if err != nil {
					t.Fatalf("ExpectedTensors(rank=%d, ep=%d) failed: %v", rank, tc.epDegree, err)
				}
				if len(tensors) == 0 {
					t.Fatalf("ExpectedTensors(rank=%d, ep=%d) returned empty slice", rank, tc.epDegree)
				}

				hasLMHead := false
				scaleCount := 0
				routedCount := 0
				for _, ts := range tensors {
					if ts.Bytes <= 0 {
						t.Fatalf("tensor %s has non-positive bytes %d", ts.Name, ts.Bytes)
					}
					if ts.Name == "lm_head.weight" {
						hasLMHead = true
					}
					if ts.IsScale {
						scaleCount++
					}
					if !ts.Replicated {
						routedCount++
						if topo.MoE == nil {
							t.Fatalf("unexpected non-replicated tensor %s in dense topology", ts.Name)
						}
						expStart, expEnd, err := (ShardSpec{EPRank: rank, EPDegree: tc.epDegree}).ExpertRange(topo.MoE.NumExperts)
						if err != nil {
							t.Fatalf("ExpertRange failed: %v", err)
						}
						if ts.Expert < expStart || ts.Expert >= expEnd {
							t.Fatalf("rank %d tensor %s has expert %d outside [%d, %d)", rank, ts.Name, ts.Expert, expStart, expEnd)
						}
					}
				}
				if topo.TieWordEmbeddings && hasLMHead {
					t.Fatalf("expected tied embeddings to omit lm_head.weight")
				}
				if !topo.TieWordEmbeddings && !hasLMHead {
					t.Fatalf("expected untied embeddings to include lm_head.weight")
				}
				if topo.DType == DTypeMXFP8 && scaleCount == 0 {
					t.Fatalf("expected MXFP8 archetype to emit .weight_scale tensors")
				}
				if topo.MoE != nil && topo.NumMoELayers() > 0 && routedCount == 0 {
					t.Fatalf("expected MoE archetype to emit routed expert tensors")
				}
			}

			const budget128GiB = int64(128) << 30
			fp := topo.EstimateFootprint(topo.DType, tc.epDegree, 2, tc.prefillLen, budget128GiB)
			if fp.TotalParams <= 0 || fp.ActiveParamsPerTok <= 0 {
				t.Fatalf("invalid parameter counts: total=%d active=%d", fp.TotalParams, fp.ActiveParamsPerTok)
			}
			if fp.WeightBytesPerRank <= 0 || fp.TotalBytesPerRank <= fp.WeightBytesPerRank {
				t.Fatalf("invalid byte footprint: weight=%d total=%d", fp.WeightBytesPerRank, fp.TotalBytesPerRank)
			}
			if !fp.FitsInHBM {
				t.Fatalf("expected compact torture topology to fit in 128 GiB HBM budget")
			}
			if topo.NumSlidingLayers() > 0 && fp.KVCacheSlidingBytes <= 0 {
				t.Fatalf("expected positive KVCacheSlidingBytes when sliding layers exist")
			}
			if topo.NumFullLayers() > 0 && fp.KVCacheFullBytes <= 0 {
				t.Fatalf("expected positive KVCacheFullBytes when full layers exist")
			}

			// 2. ExecutionPlan generation for M=1, M=9, and M=64.
			batchCases := []struct {
				m          int
				wantRegime string
			}{
				{m: 1, wantRegime: "decode_gemv"},
				{m: 9, wantRegime: "speculative_verify_tensorcore"},
				{m: 64, wantRegime: "prefill_tensorcore"},
			}
			for _, bc := range batchCases {
				plan, err := BuildExecutionPlan(topo, bc.m, tc.epDegree, "sm_103a")
				if err != nil {
					t.Fatalf("BuildExecutionPlan(M=%d) failed: %v", bc.m, err)
				}
				if plan.Regime != bc.wantRegime {
					t.Fatalf("M=%d regime=%q, want %q", bc.m, plan.Regime, bc.wantRegime)
				}
				if len(plan.StageDispatches) == 0 {
					t.Fatalf("M=%d produced empty StageDispatches", bc.m)
				}
				if topo.MoE != nil && topo.NumMoELayers() > 0 {
					if plan.MoESchedule.TotalRoutedTokens != bc.m*topo.MoE.TopK {
						t.Fatalf("M=%d MoESchedule.TotalRoutedTokens=%d, want %d",
							bc.m, plan.MoESchedule.TotalRoutedTokens, bc.m*topo.MoE.TopK)
					}
					if tc.epDegree > 1 && !plan.UsesNVLS {
						t.Fatalf("M=%d ep=%d expected UsesNVLS=true on sm_103a", bc.m, tc.epDegree)
					}
				}
				if topo.DType == DTypeMXFP8 {
					if !plan.UsesTCGen05 || plan.TCGen05 == nil {
						t.Fatalf("M=%d MXFP8 expected UsesTCGen05=true and non-nil TCGen05 plan", bc.m)
					}
					ptx, err := EmitTCGen05PTX(*plan.TCGen05)
					if err != nil {
						t.Fatalf("EmitTCGen05PTX failed: %v", err)
					}
					if !strings.Contains(ptx, "tcgen05.mma") {
						t.Fatalf("expected emitted PTX to contain tcgen05.mma")
					}
				}
			}

			// 3. Speculative verification (WholeStepSpecController) with partial draft acceptance & rollback.
			maxSeq := tc.prefillLen + tc.draftK + 32
			if topo.MaxSeqLen > maxSeq {
				maxSeq = topo.MaxSeqLen
			}
			ctrl, err := NewWholeStepSpecControllerFromTopology(topo, tc.draftK, topo.SlidingWindow, maxSeq)
			if err != nil {
				t.Fatalf("NewWholeStepSpecControllerFromTopology failed: %v", err)
			}

			stride := ctrl.NumKVHeads * ctrl.HeadDim
			kVec := make([]float32, stride)
			vVec := make([]float32, stride)

			// Prefill all ring and full layers up to tc.prefillLen (for ArchetypeLongContextHybridRing, 80 > 4*16).
			for pos := 0; pos < tc.prefillLen; pos++ {
				for i := 0; i < stride; i++ {
					kVec[i] = float32(math.Sin(float64(pos*17+i*5)*0.03)) * 0.75
					vVec[i] = float32(math.Cos(float64(pos*13+i*7)*0.03)) * 0.75
				}
				for _, r := range ctrl.RingLayers {
					if err := r.WriteToken(pos, kVec, vVec); err != nil {
						t.Fatalf("ring WriteToken(pos=%d) failed: %v", pos, err)
					}
				}
				for _, f := range ctrl.FullLayers {
					if err := f.WriteCommittedToken(pos, kVec, vVec); err != nil {
						t.Fatalf("full WriteCommittedToken(pos=%d) failed: %v", pos, err)
					}
				}
			}
			ctrl.CommittedPos = tc.prefillLen

			// Build reference ring caches that only receive committed writes for bit-exact comparison.
			refRings := make([]*SlidingRingKV, len(ctrl.RingLayers))
			for rIdx, r := range ctrl.RingLayers {
				rr, err := NewSlidingRingKV(r.WindowSize, r.NumKVHeads, r.HeadDim)
				if err != nil {
					t.Fatalf("NewSlidingRingKV reference failed: %v", err)
				}
				copy(rr.K, r.K)
				copy(rr.V, r.V)
				copy(rr.SlotPosTag, r.SlotPosTag)
				rr.CommittedPos = r.CommittedPos
				refRings[rIdx] = rr

				// Check tiled online-softmax vs two-pass reference on prefilled ring.
				q := make([]float32, ctrl.NumQHeads*ctrl.HeadDim)
				for i := range q {
					q[i] = float32(math.Cos(float64(i+rIdx)*0.11)) * 0.5
				}
				tiledOut, err := r.AttendTiledOnlineSoftmax(q, tc.prefillLen-1, 0)
				if err != nil {
					t.Fatalf("AttendTiledOnlineSoftmax failed: %v", err)
				}
				twoPassOut, err := r.AttendTwoPassReference(q, tc.prefillLen-1, 0)
				if err != nil {
					t.Fatalf("AttendTwoPassReference failed: %v", err)
				}
				for i := range tiledOut {
					if diff := math.Abs(float64(tiledOut[i] - twoPassOut[i])); diff > 1e-4 {
						t.Fatalf("ring %d tiled vs two-pass diff at %d: %g > 1e-4", rIdx, i, diff)
					}
				}
			}

			numVerify := tc.draftK + 1
			wantAccepted := tc.draftK / 2
			if wantAccepted == 0 {
				wantAccepted = 1
			}

			// Begin speculative step across all ring layers and write M = K+1 speculative tokens.
			for _, r := range ctrl.RingLayers {
				r.BeginSpecStep()
			}
			specKAll := make([]float32, numVerify*stride)
			specVAll := make([]float32, numVerify*stride)
			for s := 0; s < numVerify; s++ {
				for i := 0; i < stride; i++ {
					valK := float32((s+1)*100+i) * 0.0125
					valV := float32((s+1)*200+i) * 0.0125
					kVec[i] = valK
					vVec[i] = valV
					specKAll[s*stride+i] = valK
					specVAll[s*stride+i] = valV
				}
				for _, r := range ctrl.RingLayers {
					if err := r.WriteToken(tc.prefillLen+s, kVec, vVec); err != nil {
						t.Fatalf("spec ring WriteToken(s=%d) failed: %v", s, err)
					}
				}
				if s <= wantAccepted {
					for _, rr := range refRings {
						if err := rr.WriteToken(tc.prefillLen+s, kVec, vVec); err != nil {
							t.Fatalf("ref ring WriteToken(s=%d) failed: %v", s, err)
						}
					}
				}
			}

			for _, f := range ctrl.FullLayers {
				if err := f.AppendSpecTokens(specKAll, specVAll, numVerify); err != nil {
					t.Fatalf("AppendSpecTokens failed: %v", err)
				}
				qVerify := make([]float32, numVerify*ctrl.NumQHeads*ctrl.HeadDim)
				for i := range qVerify {
					qVerify[i] = float32(math.Sin(float64(i)*0.05)) * 0.4
				}
				attnOut, err := f.AttendVerifyMQA(qVerify, tc.prefillLen, numVerify, nil, 0)
				if err != nil {
					t.Fatalf("AttendVerifyMQA failed: %v", err)
				}
				if len(attnOut) != len(qVerify) {
					t.Fatalf("AttendVerifyMQA output len=%d, want %d", len(attnOut), len(qVerify))
				}
			}

			// Capture hidden states across all layers for tap conditioning.
			hidden := make([]float32, numVerify*ctrl.HiddenDim)
			for i := range hidden {
				hidden[i] = float32(math.Cos(float64(i)*0.09)) * 0.3
			}
			for l := 0; l < ctrl.NumLayers; l++ {
				if _, err := ctrl.Tap.CaptureLayer(l, numVerify, hidden); err != nil {
					t.Fatalf("CaptureLayer(%d) failed: %v", l, err)
				}
			}

			// Construct draft tokens and target logits yielding exactly wantAccepted accepted tokens.
			draftTokens := make([]int32, tc.draftK)
			for i := 0; i < tc.draftK; i++ {
				draftTokens[i] = int32((i*3 + 7) % ctrl.VocabSize)
			}
			targetLogits := make([]float32, numVerify*ctrl.VocabSize)
			for r := 0; r < numVerify; r++ {
				for v := 0; v < ctrl.VocabSize; v++ {
					targetLogits[r*ctrl.VocabSize+v] = -5.0
				}
				var winTok int32
				if r < wantAccepted {
					winTok = draftTokens[r]
				} else {
					winTok = (draftTokens[0] + int32(r*11+19)) % int32(ctrl.VocabSize)
					if r < tc.draftK && winTok == draftTokens[r] {
						winTok = (winTok + 1) % int32(ctrl.VocabSize)
					}
				}
				targetLogits[r*ctrl.VocabSize+int(winTok)] = 15.0
			}

			stepRes, err := ctrl.ExecuteStep(draftTokens, targetLogits, make([]int32, ctrl.NumLayers))
			if err != nil {
				t.Fatalf("ExecuteStep failed: %v", err)
			}
			if stepRes.Halted {
				t.Fatalf("unexpected Halted=true in normal speculative verification step")
			}
			if stepRes.AcceptedCount != wantAccepted {
				t.Fatalf("AcceptedCount=%d, want %d", stepRes.AcceptedCount, wantAccepted)
			}
			if stepRes.CommittedPosAfter != tc.prefillLen+wantAccepted+1 {
				t.Fatalf("CommittedPosAfter=%d, want %d", stepRes.CommittedPosAfter, tc.prefillLen+wantAccepted+1)
			}
			if len(stepRes.NextDraftTokens) != tc.draftK {
				t.Fatalf("NextDraftTokens len=%d, want %d", len(stepRes.NextDraftTokens), tc.draftK)
			}

			// Verify bit-for-bit identity of rolled-back SlidingRingKV against reference rings.
			for rIdx, r := range ctrl.RingLayers {
				rr := refRings[rIdx]
				if r.CommittedPos != rr.CommittedPos {
					t.Fatalf("ring %d CommittedPos=%d, want %d", rIdx, r.CommittedPos, rr.CommittedPos)
				}
				for sIdx := range r.SlotPosTag {
					if r.SlotPosTag[sIdx] != rr.SlotPosTag[sIdx] {
						t.Fatalf("ring %d slot %d PosTag=%d, want %d", rIdx, sIdx, r.SlotPosTag[sIdx], rr.SlotPosTag[sIdx])
					}
				}
				for i := range r.K {
					if math.Float32bits(r.K[i]) != math.Float32bits(rr.K[i]) {
						t.Fatalf("ring %d K[%d] bits=%#x, want %#x", rIdx, i, math.Float32bits(r.K[i]), math.Float32bits(rr.K[i]))
					}
					if math.Float32bits(r.V[i]) != math.Float32bits(rr.V[i]) {
						t.Fatalf("ring %d V[%d] bits=%#x, want %#x", rIdx, i, math.Float32bits(r.V[i]), math.Float32bits(rr.V[i]))
					}
				}
			}

			// Verify FullVerifyKV committed length and zeroed rejected speculative tail.
			for fIdx, f := range ctrl.FullLayers {
				if f.CommittedLen != tc.prefillLen+wantAccepted+1 {
					t.Fatalf("full layer %d CommittedLen=%d, want %d", fIdx, f.CommittedLen, tc.prefillLen+wantAccepted+1)
				}
				if f.SpecLen != 0 {
					t.Fatalf("full layer %d SpecLen=%d after commit, want 0", fIdx, f.SpecLen)
				}
				tailStart := f.CommittedLen * stride
				tailEnd := (tc.prefillLen + numVerify) * stride
				for i := tailStart; i < tailEnd; i++ {
					if f.K[i] != 0 || f.V[i] != 0 {
						t.Fatalf("full layer %d rejected tail not zeroed at index %d", fIdx, i)
					}
				}
			}

			graphPlan, err := ctrl.BuildSpecGraphPlan()
			if err != nil {
				t.Fatalf("BuildSpecGraphPlan failed: %v", err)
			}
			if graphPlan.HostSyncPoints != 0 {
				t.Fatalf("expected 0 host sync points, got %d", graphPlan.HostSyncPoints)
			}
			if len(graphPlan.Nodes) == 0 {
				t.Fatalf("expected non-empty CUDA graph nodes")
			}

			// 4. Continuous batching (BatchEngine + PrefixCache) under concurrent requests.
			engCfg := DefaultBatchEngineConfig(topo)
			engCfg.MaxBatchSize = 4
			engCfg.PrefillChunkSize = 16
			engCfg.PageTokens = DefaultKVPageTokens
			engCfg.MaxCachePages = 128
			engCfg.DefaultSpecDraftK = tc.draftK
			engCfg.CoalesceWindow = 500 * time.Microsecond
			engCfg.StepDelay = 50 * time.Microsecond

			engine, err := NewBatchEngine(engCfg)
			if err != nil {
				t.Fatalf("NewBatchEngine failed: %v", err)
			}
			defer func() {
				_ = engine.Close()
			}()

			sharedPrefix := make([]int32, 2*DefaultKVPageTokens)
			for i := range sharedPrefix {
				sharedPrefix[i] = int32((i + 11) % topo.VocabSize)
			}
			warmKV := BuildHybridKVState(topo, sharedPrefix, DefaultKVPageTokens)
			if _, err := engine.PrefixCache().InsertPrefix(sharedPrefix, warmKV); err != nil {
				t.Fatalf("InsertPrefix failed: %v", err)
			}

			const numConcurrent = 4
			var wg sync.WaitGroup
			errCh := make(chan error, numConcurrent)
			for reqIdx := 0; reqIdx < numConcurrent; reqIdx++ {
				wg.Add(1)
				go func(id int) {
					defer wg.Done()
					promptToks := make([]int32, len(sharedPrefix)+8)
					copy(promptToks, sharedPrefix)
					for j := len(sharedPrefix); j < len(promptToks); j++ {
						promptToks[j] = int32((id*19 + j + 3) % topo.VocabSize)
					}
					ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
					defer cancel()
					resp, err := engine.Submit(ctx, GenerateRequest{
						RequestID:    fmt.Sprintf("%s-req-%d", tc.name, id),
						PromptTokens: promptToks,
						MaxNewTokens: 8,
						SpecDraftK:   tc.draftK,
					})
					if err != nil {
						errCh <- fmt.Errorf("request %d failed: %w", id, err)
						return
					}
					if !resp.PrefixCacheHit || resp.CachedPrefixTokens != len(sharedPrefix) {
						errCh <- fmt.Errorf("request %d expected prefix cache hit of %d tokens, got hit=%v cached=%d",
							id, len(sharedPrefix), resp.PrefixCacheHit, resp.CachedPrefixTokens)
						return
					}
					if len(resp.GeneratedTokens) != 8 {
						errCh <- fmt.Errorf("request %d generated %d tokens, want 8", id, len(resp.GeneratedTokens))
						return
					}
				}(reqIdx)
			}
			wg.Wait()
			close(errCh)
			for err := range errCh {
				t.Fatal(err)
			}

			st := engine.Stats()
			if st.TotalRequests != numConcurrent {
				t.Fatalf("TotalRequests=%d, want %d", st.TotalRequests, numConcurrent)
			}
			if st.PrefixCache.Hits < numConcurrent {
				t.Fatalf("PrefixCache.Hits=%d, want >= %d", st.PrefixCache.Hits, numConcurrent)
			}
		})
	}
}

func FuzzParseTopologyJSON(f *testing.F) {
	seeds := []string{
		`{"hidden_size":256,"intermediate_size":1024,"num_layers":4,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":32,"vocab_size":4096,"dtype":"bf16"}`,
		`{"hidden_size":256,"intermediate_size":1024,"num_hidden_layers":4,"num_attention_heads":8,"num_key_value_heads":2,"vocab_size":4096,"sliding_window":64,"global_attn_every_n":2,"num_experts":8,"top_k":2,"score_func":"sigmoid","route_norm":true}`,
		`{"text_config":{"hidden_size":128,"intermediate_size":512,"num_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":1024,"quantization_config":{"quant_method":"mxfp8","block_size":32,"data_format":"e4m3","scale_format":"ue8m0"}}}`,
		`{"hidden_size":-1,"num_layers":0}`,
		`{"hidden_size":100,"intermediate_size":300,"num_layers":2,"num_attention_heads":7,"num_key_value_heads":3,"vocab_size":500,"dtype":"mxfp8"}`,
		`{}`,
		`not-valid-json`,
	}
	for _, s := range seeds {
		f.Add([]byte(s))
	}

	f.Fuzz(func(t *testing.T, data []byte) {
		topo, err := ParseTopologyJSON(bytes.NewReader(data))
		if err != nil {
			return
		}
		if topo == nil {
			t.Fatalf("ParseTopologyJSON returned nil topology without error")
		}
		// Ensure Validate never panics on any parsed topology.
		if err := topo.Validate(); err != nil {
			return
		}
		// Bound dimensions before calling ExpectedTensors / EstimateFootprint so fuzzing stays fast.
		if topo.NumLayers <= 64 && topo.HiddenSize <= 8192 && topo.IntermediateSize <= 32768 && topo.VocabSize <= 262144 {
			if topo.MoE == nil || (topo.MoE.NumExperts <= 64 && topo.MoE.ExpertInterSize <= 8192) {
				_, _ = topo.ExpectedTensors(0, 1)
				_ = topo.EstimateFootprint(topo.DType, 1, 1, 128, 80<<30)
			}
		}
	})
}

func FuzzMXFP8QuantizeRoundTrip(f *testing.F) {
	seed0 := make([]byte, 32*4)
	seed1 := make([]byte, 64*4)
	for i := 0; i < 64; i++ {
		v := float32(math.Sin(float64(i)*0.25) * 12.5)
		binary.LittleEndian.PutUint32(seed1[i*4:], math.Float32bits(v))
	}
	seed2 := make([]byte, 32*4)
	for i := 0; i < 32; i++ {
		v := float32((i - 16) * 100)
		binary.LittleEndian.PutUint32(seed2[i*4:], math.Float32bits(v))
	}
	f.Add(seed0)
	f.Add(seed1)
	f.Add(seed2)

	f.Fuzz(func(t *testing.T, raw []byte) {
		// Pad or truncate raw bytes to at least 1 block of 32 float32 values (128 bytes) and at most 8 blocks.
		const blockBytes = 32 * 4
		if len(raw) == 0 {
			raw = make([]byte, blockBytes)
		}
		if len(raw) > 8*blockBytes {
			raw = raw[:8*blockBytes]
		}
		if rem := len(raw) % blockBytes; rem != 0 {
			pad := make([]byte, blockBytes-rem)
			raw = append(raw, pad...)
		}

		numFloats := len(raw) / 4
		src := make([]float32, numFloats)
		for i := 0; i < numFloats; i++ {
			src[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		}

		qData, qScales, err := QuantizeBlock32MXFP8(src)
		if err != nil {
			t.Fatalf("QuantizeBlock32MXFP8 failed on 32-aligned slice: %v", err)
		}
		deq, err := DequantizeMXFP8(qData, qScales)
		if err != nil {
			t.Fatalf("DequantizeMXFP8 failed: %v", err)
		}
		if len(deq) != len(src) {
			t.Fatalf("DequantizeMXFP8 length %d != %d", len(deq), len(src))
		}

		numBlocks := numFloats / 32
		for b := 0; b < numBlocks; b++ {
			base := b * 32
			blockHasNaNOrInf := false
			var maxAbs float32
			for i := 0; i < 32; i++ {
				v := src[base+i]
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					blockHasNaNOrInf = true
					break
				}
				av := float32(math.Abs(float64(v)))
				if av > maxAbs {
					maxAbs = av
				}
			}
			if blockHasNaNOrInf {
				continue
			}

			// Finite block whose scale does not overflow float32 when multiplied by 448.0 (maxAbs <= 1e36).
			if maxAbs <= 1e36 {
				for i := 0; i < 32; i++ {
					d := deq[base+i]
					if math.IsNaN(float64(d)) || math.IsInf(float64(d), 0) {
						t.Fatalf("finite input block (maxAbs=%g) produced non-finite dequantized value %v at %d", maxAbs, d, i)
					}
				}
			}

			// When maxAbs is within the non-clamped E8M0 dynamic range [1e-34, 1e34],
			// verify block-relative quantization error is bounded by E4M3 precision.
			if maxAbs >= 1e-34 && maxAbs <= 1e34 {
				for i := 0; i < 32; i++ {
					orig := float64(src[base+i])
					rec := float64(deq[base+i])
					relToBlockMax := math.Abs(orig-rec) / float64(maxAbs)
					if relToBlockMax > 0.16 {
						t.Fatalf("block %d elem %d: |%g - %g| / maxAbs(%g) = %g > 0.16",
							b, i, orig, rec, maxAbs, relToBlockMax)
					}
				}
			}
		}
	})
}

func FuzzSlidingRingSpecRollback(f *testing.F) {
	f.Add(uint8(8), uint8(20), uint8(4), uint8(2))
	f.Add(uint8(16), uint8(64), uint8(6), uint8(0))
	f.Add(uint8(4), uint8(15), uint8(8), uint8(3))
	f.Add(uint8(1), uint8(5), uint8(3), uint8(3))

	f.Fuzz(func(t *testing.T, winRaw, prefillRaw, draftKRaw, acceptedRaw uint8) {
		windowSize := int(winRaw%32) + 1
		prefillSteps := int(prefillRaw % 96)
		draftK := int(draftKRaw%12) + 1
		acceptedCount := int(acceptedRaw) % (draftK + 1)

		const (
			numKVHeads = 2
			headDim    = 8
			stride     = numKVHeads * headDim
		)

		ringSpec, err := NewSlidingRingKV(windowSize, numKVHeads, headDim)
		if err != nil {
			t.Fatalf("NewSlidingRingKV failed: %v", err)
		}
		ringRef, err := NewSlidingRingKV(windowSize, numKVHeads, headDim)
		if err != nil {
			t.Fatalf("NewSlidingRingKV reference failed: %v", err)
		}

		kVec := make([]float32, stride)
		vVec := make([]float32, stride)

		for pos := 0; pos < prefillSteps; pos++ {
			for i := 0; i < stride; i++ {
				kVec[i] = float32(pos*31+i*7+1) * 0.05
				vVec[i] = float32(pos*29+i*11+3) * -0.05
			}
			if err := ringSpec.WriteToken(pos, kVec, vVec); err != nil {
				t.Fatalf("ringSpec prefill WriteToken(%d) failed: %v", pos, err)
			}
			if err := ringRef.WriteToken(pos, kVec, vVec); err != nil {
				t.Fatalf("ringRef prefill WriteToken(%d) failed: %v", pos, err)
			}
		}

		// Begin speculative step and write K+1 tokens to ringSpec, while writing only acceptedCount+1 committed tokens to ringRef.
		ringSpec.BeginSpecStep()
		numVerify := draftK + 1
		for s := 0; s < numVerify; s++ {
			pos := prefillSteps + s
			for i := 0; i < stride; i++ {
				kVec[i] = float32((s+1)*1000+pos*13+i) * 0.125
				vVec[i] = float32((s+1)*2000+pos*17+i) * -0.125
			}
			if err := ringSpec.WriteToken(pos, kVec, vVec); err != nil {
				t.Fatalf("ringSpec spec WriteToken(%d) failed: %v", pos, err)
			}
			if s <= acceptedCount {
				if err := ringRef.WriteToken(pos, kVec, vVec); err != nil {
					t.Fatalf("ringRef committed WriteToken(%d) failed: %v", pos, err)
				}
			}
		}

		if err := ringSpec.RollbackSpecStep(acceptedCount); err != nil {
			t.Fatalf("RollbackSpecStep(%d) failed: %v", acceptedCount, err)
		}
		if err := ringSpec.CommitSpecStep(acceptedCount); err != nil {
			t.Fatalf("CommitSpecStep(%d) failed: %v", acceptedCount, err)
		}

		if ringSpec.CommittedPos != ringRef.CommittedPos {
			t.Fatalf("CommittedPos=%d, want %d", ringSpec.CommittedPos, ringRef.CommittedPos)
		}
		for slot := 0; slot < windowSize; slot++ {
			if ringSpec.SlotPosTag[slot] != ringRef.SlotPosTag[slot] {
				t.Fatalf("slot %d SlotPosTag=%d, want %d", slot, ringSpec.SlotPosTag[slot], ringRef.SlotPosTag[slot])
			}
		}
		for i := range ringSpec.K {
			if math.Float32bits(ringSpec.K[i]) != math.Float32bits(ringRef.K[i]) {
				t.Fatalf("K[%d] bits=%#x != ref %#x", i, math.Float32bits(ringSpec.K[i]), math.Float32bits(ringRef.K[i]))
			}
			if math.Float32bits(ringSpec.V[i]) != math.Float32bits(ringRef.V[i]) {
				t.Fatalf("V[%d] bits=%#x != ref %#x", i, math.Float32bits(ringSpec.V[i]), math.Float32bits(ringRef.V[i]))
			}
		}
	})
}

func FuzzTMADescriptorBuilder(f *testing.F) {
	f.Add(uint64(0x100000), uint64(128), uint64(64), uint64(256), uint32(64), uint32(32), uint8(Swizzle128B))
	f.Add(uint64(0x100004), uint64(128), uint64(64), uint64(256), uint32(64), uint32(32), uint8(SwizzleNone))
	f.Add(uint64(0), uint64(64), uint64(64), uint64(128), uint32(16), uint32(16), uint8(Swizzle32B))
	f.Add(uint64(0x200000), uint64(256), uint64(128), uint64(260), uint32(32), uint32(32), uint8(Swizzle64B))

	f.Fuzz(func(t *testing.T, globalAddr, width, height, rowStride uint64, boxW, boxH uint32, swizzleRaw uint8) {
		const elemBytes uint8 = 2
		swizzle := TMASwizzleMode(swizzleRaw % 6)
		desc, err := BuildTMADescriptor2D(globalAddr, elemBytes, width, height, rowStride, boxW, boxH, swizzle, L2Promo128B)

		rowBoxBytes := uint64(boxW) * uint64(elemBytes)
		unaligned := globalAddr == 0 ||
			globalAddr%16 != 0 ||
			width == 0 ||
			height == 0 ||
			boxW == 0 || boxW > 256 ||
			boxH == 0 || boxH > 256 ||
			uint64(boxW) > width ||
			uint64(boxH) > height ||
			rowStride < width*uint64(elemBytes) ||
			rowStride%16 != 0 ||
			rowBoxBytes%16 != 0 ||
			swizzle > Swizzle128B ||
			(swizzle == Swizzle32B && rowBoxBytes < 32) ||
			(swizzle == Swizzle64B && rowBoxBytes < 64) ||
			(swizzle == Swizzle128B && rowBoxBytes < 128)

		if unaligned {
			if err == nil {
				t.Fatalf("expected BuildTMADescriptor2D to reject invalid/unaligned parameters: addr=%#x w=%d h=%d stride=%d boxW=%d boxH=%d swizzle=%d",
					globalAddr, width, height, rowStride, boxW, boxH, swizzle)
			}
			return
		}
		if err != nil {
			t.Fatalf("expected valid TMA parameters to succeed, got error: %v", err)
		}
		if desc.GlobalAddr() != globalAddr {
			t.Fatalf("GlobalAddr()=%#x, want %#x", desc.GlobalAddr(), globalAddr)
		}
		if desc.Rank() != 2 {
			t.Fatalf("Rank()=%d, want 2", desc.Rank())
		}
		if desc.ElemBytes() != elemBytes {
			t.Fatalf("ElemBytes()=%d, want %d", desc.ElemBytes(), elemBytes)
		}
		if desc.Swizzle() != swizzle {
			t.Fatalf("Swizzle()=%v, want %v", desc.Swizzle(), swizzle)
		}
		if gotDims := desc.GlobalDims(); gotDims[0] != width || gotDims[1] != height {
			t.Fatalf("GlobalDims()=%v, want [%d, %d, 1]", gotDims, width, height)
		}
		if gotBox := desc.BoxDims(); gotBox[0] != boxW || gotBox[1] != boxH {
			t.Fatalf("BoxDims()=%v, want [%d, %d, 1]", gotBox, boxW, boxH)
		}
	})
}

func TestCLISubcommandMatrix(t *testing.T) {
	tmpDir := t.TempDir()
	cfgPath := filepath.Join(tmpDir, "archetype_config.json")
	archetype := multiArchitectureMatrixCases()[1].build()
	cfgBytes, err := json.MarshalIndent(archetype, "", "  ")
	if err != nil {
		t.Fatalf("MarshalIndent archetype failed: %v", err)
	}
	if err := os.WriteFile(cfgPath, cfgBytes, 0o644); err != nil {
		t.Fatalf("WriteFile(%s) failed: %v", cfgPath, err)
	}

	tests := []struct {
		name       string
		args       []string
		wantExit   int
		wantStdout string
		wantStderr string
		checkJSON  bool
	}{
		{
			name:       "help_flag",
			args:       []string{"--help"},
			wantExit:   0,
			wantStdout: "Usage: mk <subcommand> [flags]",
		},
		{
			name:       "inspect_text",
			args:       []string{"inspect", "-config", cfgPath, "-ep", "2"},
			wantExit:   0,
			wantStdout: "FitsHBM",
		},
		{
			name:      "inspect_json",
			args:      []string{"inspect", "-config", cfgPath, "-ep", "2", "-json"},
			wantExit:  0,
			checkJSON: true,
		},
		{
			name:       "quantize_synthetic_demo",
			args:       []string{"quantize", "-synthetic-demo"},
			wantExit:   0,
			wantStdout: "MXFP8 Synthetic Demo",
		},
		{
			name:      "plan_json",
			args:      []string{"plan", "-config", cfgPath, "-m", "9", "-ep", "2", "-arch", "sm_103a", "-json"},
			wantExit:  0,
			checkJSON: true,
		},
		{
			name:       "compile_ptx",
			args:       []string{"compile", "-config", cfgPath, "-arch", "sm_103a", "-emit", "ptx"},
			wantExit:   0,
			wantStdout: "tcgen05.mma",
		},
		{
			name:       "compile_cu",
			args:       []string{"compile", "-preset", "small", "-arch", "sm_103a", "-emit", "cu"},
			wantExit:   0,
			wantStdout: "mk_gemv_bf16_vec8",
		},
		{
			name:      "verify_json",
			args:      []string{"verify", "-seq-len", "256", "-window", "64", "-draft-k", "4", "-json"},
			wantExit:  0,
			checkJSON: true,
		},
		{
			name:      "serve_bench_json",
			args:      []string{"serve", "-config", cfgPath, "-bench", "-concurrency", "2", "-requests", "4", "-prompt-tokens", "32", "-max-tokens", "8", "-json"},
			wantExit:  0,
			checkJSON: true,
		},
		{
			name:      "qualify_json",
			args:      []string{"qualify", "-arch", "sm_103a", "-device", "NVIDIA GB300", "-gpus", "8", "-json"},
			wantExit:  0,
			checkJSON: true,
		},
		{
			name:       "error_no_args",
			args:       nil,
			wantExit:   2,
			wantStderr: "Usage: mk <subcommand> [flags]",
		},
		{
			name:       "error_unknown_subcommand",
			args:       []string{"nonexistent-subcommand"},
			wantExit:   2,
			wantStderr: "unknown subcommand",
		},
		{
			name:       "error_unknown_flag",
			args:       []string{"inspect", "-not-a-valid-flag"},
			wantExit:   1,
			wantStderr: "flag provided but not defined",
		},
		{
			name:       "error_quantize_missing_dirs",
			args:       []string{"quantize"},
			wantExit:   1,
			wantStderr: "both -in and -out are required",
		},
	}

	for _, tc := range tests {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			code := run(tc.args, &stdout, &stderr)
			if code != tc.wantExit {
				t.Fatalf("run(%v) exit=%d, want %d\nstdout: %s\nstderr: %s",
					tc.args, code, tc.wantExit, stdout.String(), stderr.String())
			}
			if tc.wantStdout != "" && !strings.Contains(stdout.String(), tc.wantStdout) {
				t.Fatalf("run(%v) stdout missing %q:\n%s", tc.args, tc.wantStdout, stdout.String())
			}
			if tc.wantStderr != "" && !strings.Contains(stderr.String(), tc.wantStderr) {
				t.Fatalf("run(%v) stderr missing %q:\n%s", tc.args, tc.wantStderr, stderr.String())
			}
			if tc.checkJSON {
				var parsed map[string]any
				if err := json.Unmarshal(stdout.Bytes(), &parsed); err != nil {
					t.Fatalf("run(%v) invalid JSON stdout: %v\nraw:\n%s", tc.args, err, stdout.String())
				}
				if len(parsed) == 0 {
					t.Fatalf("run(%v) produced empty JSON object", tc.args)
				}
			}
		})
	}
}
