//go:build !tpu

package main

import (
	"strings"
	"testing"

	"github.com/tmc/fuzztape/budget"

	"github.com/tmc/lib/examples/internal/pdsim"
)

func makePPPromptTokens(prefix []int32, suffixSeed int32, suffixLen int) []int32 {
	out := make([]int32, len(prefix)+suffixLen)
	copy(out, prefix)
	for i := range suffixLen {
		out[len(prefix)+i] = suffixSeed + int32(i*7)
	}
	return out
}

func TestServePPWavePPAdmitMaterializeCancelDrain(t *testing.T) {
	for _, multiBlock := range []bool{false, true} {
		name := "single-block-nodes"
		if multiBlock {
			name = "multi-block-nodes"
		}
		t.Run(name, func(t *testing.T) {
			ledger := new(budget.Ledger)
			ranges := []serveLayerRange{{0, 6}, {6, 16}} // unequal 16-layer split
			w, err := newServePPWavePP(ranges, servePPWavePPConfig{
				StageBlocks:     []int{48, 32},
				StageFloors:     []int{1, 1},
				BlockSize:       servePrefixBlockTokens,
				MultiBlockNodes: multiBlock,
				DebugInvariants: true,
				Ledger:          ledger,
			})
			if err != nil {
				t.Fatalf("newServePPWavePP: %v", err)
			}

			prefix := make([]int32, 128) // 8 blocks of 16 tokens
			for i := range prefix {
				prefix[i] = int32(100 + i)
			}
			p1 := makePPPromptTokens(prefix, 1000, 16) // 144 tokens (9 whole blocks)
			p2 := makePPPromptTokens(prefix, 2000, 16)
			p3 := makePPPromptTokens(prefix, 3000, 32) // 160 tokens (10 whole blocks)

			// 1. Cold prompt p1 prefills in 32-token chunks and finishes cleanly.
			cached1, restores1, err := w.preparePrompt(1, 0, p1)
			if err != nil {
				t.Fatalf("preparePrompt(1): %v", err)
			}
			if cached1 != 0 || len(restores1[0]) != 0 || len(restores1[1]) != 0 {
				t.Fatalf("cold p1 got cached=%d restores=%v, want 0", cached1, restores1)
			}
			for pos := 32; pos <= len(p1); pos += 32 {
				stores := w.queueStores(1, min(pos, len(p1)))
				if len(stores) != 2 || len(stores[0]) == 0 || len(stores[0]) != len(stores[1]) {
					t.Fatalf("chunk pos=%d stores=%v", pos, stores)
				}
				if err := w.onStepCompleted([]int64{1}); err != nil {
					t.Fatalf("onStepCompleted(1): %v", err)
				}
			}
			if stores := w.queueStores(1, len(p1)); len(stores) != 0 && len(stores[0]) != 0 {
				if err := w.onStepCompleted([]int64{1}); err != nil {
					t.Fatalf("onStepCompleted(1 tail): %v", err)
				}
			}
			if err := w.endPrompt(1, true); err != nil {
				t.Fatalf("endPrompt(1): %v", err)
			}

			// 2. Warm prompt p2 hits all 8 prefix blocks (128 tokens) on both stages.
			cached2, restores2, err := w.preparePrompt(2, 1, p2)
			if err != nil {
				t.Fatalf("preparePrompt(2): %v", err)
			}
			if cached2 != 128 {
				t.Fatalf("warm p2 cachedTokens = %d, want 128", cached2)
			}
			if len(restores2[0]) != 16 || len(restores2[1]) != 16 {
				t.Fatalf("warm p2 restore pairs = (%d, %d), want (16, 16)", len(restores2[0]), len(restores2[1]))
			}
			stores2 := w.queueStores(2, len(p2))
			if len(stores2[0]) != 2 || len(stores2[1]) != 2 {
				t.Fatalf("warm p2 store pairs = (%d, %d), want (2, 2) for 1 suffix block", len(stores2[0]), len(stores2[1]))
			}
			if err := w.onStepCompleted([]int64{2}); err != nil {
				t.Fatalf("onStepCompleted(2): %v", err)
			}
			if err := w.endPrompt(2, true); err != nil {
				t.Fatalf("endPrompt(2): %v", err)
			}

			// 3. Prompt p3 hits 128 tokens, runs chunk 1, then cancels mid-wave.
			cached3, _, err := w.preparePrompt(3, 2, p3)
			if err != nil {
				t.Fatalf("preparePrompt(3): %v", err)
			}
			if cached3 != 128 {
				t.Fatalf("p3 cachedTokens = %d, want 128", cached3)
			}
			_ = w.queueStores(3, 144) // partial prefill before cancel
			if err := w.onStepCompleted([]int64{3}); err != nil {
				t.Fatalf("onStepCompleted(3): %v", err)
			}
			if err := w.endPrompt(3, false); err != nil {
				t.Fatalf("endPrompt(3, cancel): %v", err)
			}
			if got := w.cancelledReqs.Load(); got != 1 {
				t.Fatalf("cancelledReqs = %d, want 1", got)
			}

			// 4. Evict 3 blocks on stage 1 only -> cross-stage divergence triggers
			// monotone reconciliation on p4.
			if ev, err := w.coord.EvictStage(1, 3); err != nil || ev != 3 {
				t.Fatalf("EvictStage(1, 3) = (%d, %v), want (3, nil)", ev, err)
			}
			p4 := makePPPromptTokens(prefix, 4000, 16)
			cached4, _, err := w.preparePrompt(4, 3, p4)
			if err != nil {
				t.Fatalf("preparePrompt(4) after stage-1 eviction: %v", err)
			}
			if cached4 >= 128 {
				t.Fatalf("p4 cachedTokens = %d, want < 128 after stage-1 eviction", cached4)
			}
			if w.coord.Stats().ReconcileTrims == 0 {
				t.Fatal("expected ReconcileTrims > 0 after unequal stage eviction")
			}
			_ = w.queueStores(4, len(p4))
			if err := w.onStepCompleted([]int64{4}); err != nil {
				t.Fatalf("onStepCompleted(4): %v", err)
			}
			if err := w.endPrompt(4, true); err != nil {
				t.Fatalf("endPrompt(4): %v", err)
			}

			// 5. Verify hit counters and leak-free drain across all ledger buckets.
			hits, total, rate := w.counters()
			if hits == 0 || total == 0 || rate <= 0 {
				t.Fatalf("unexpected counters hits=%d total=%d rate=%.4f", hits, total, rate)
			}
			if err := w.drainAndVerify(); err != nil {
				t.Fatalf("drainAndVerify: %v", err)
			}
			for _, res := range []string{"tree-pin", "stage-lease", "escrow-free", "escrow-victim", "cache-pin", "seq-alloc"} {
				if got := ledger.Outstanding(res); got != 0 {
					t.Fatalf("after drain ledger %q outstanding=%d, want 0", res, got)
				}
			}
		})
	}
}

// TestServePPWavePPModelledCost verifies the pdsim-modelled cost breakdown for
// P=2 Llama-3.2-1B-Instruct under both balanced ([0,8)+[8,16)) and unequal
// ([0,6)+[6,16)) stage splits, ensuring every row carries its basis tag and
// link time remains [unverified] (no multi-GPU speedup claim on single GB10).
func TestServePPWavePPModelledCost(t *testing.T) {
	shape := pdsim.PPModelShape{
		Layers:           16,
		HiddenSize:       2048,
		IntermediateSize: 8192,
		QHeads:           32,
		KVHeads:          8,
		HeadDim:          64,
		VocabSize:        128256,
		WeightBytes:      2,
		KVElementBytes:   2,
		ActivationBytes:  4,
		TiedEmbeddings:   true,
	}
	prof := pdsim.PPOpProfile{
		Receipt: pdsim.PPReceipt{
			GPU:           "NVIDIA GB10 (sm_121)",
			Driver:        "580.178.04",
			CUDA:          "13.0",
			Commit:        "5537c25c8c",
			Model:         "Llama-3.2-1B-Instruct",
			DType:         "bf16",
			SourcePath:    "host-fixture:gb10-1b-bf16",
			SHA256:        strings.Repeat("ab", 32),
			DecodeRows:    0,
			PromptRows:    144,
			ContextTokens: 2048,
		},
		OpMS: map[string]float64{
			"embed":          0.20,
			"norm":           1.60,
			"qkv":            4.80,
			"rope-store":     0.80,
			"tile-attention": 3.20,
			"o":              3.20,
			"gate-up":        6.40,
			"swiglu":         0.80,
			"down":           4.80,
			"final-norm":     0.10,
			"lm-head":        0.90,
			"argmax":         0.05,
		},
		Fitted: true,
	}

	for _, tc := range []struct {
		name   string
		ranges []pdsim.PPStageRange
	}{
		{"balanced_8_8", []pdsim.PPStageRange{{Lo: 0, Hi: 8}, {Lo: 8, Hi: 16}}},
		{"unequal_6_10", []pdsim.PPStageRange{{Lo: 0, Hi: 6}, {Lo: 6, Hi: 16}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rep, err := pdsim.EvaluatePP(pdsim.PPConfig{
				Shape:         shape,
				Stages:        2,
				StageRanges:   tc.ranges,
				Microbatches:  4,
				StepRows:      32,
				ContextTokens: 2048,
				OpProfile:     prof,
			})
			if err != nil {
				t.Fatalf("EvaluatePP: %v", err)
			}
			md, err := pdsim.FormatPPReport(rep)
			if err != nil {
				t.Fatalf("FormatPPReport: %v", err)
			}
			if !strings.Contains(md, string(pdsim.PPBasisUnverified)) {
				t.Fatalf("expected [unverified] row for single-GB10 link time:\n%s", md)
			}
			if !strings.Contains(md, string(pdsim.PPBasisModel)) {
				t.Fatalf("expected [model] rows in report:\n%s", md)
			}
			if rep.StageReports[0].KVBytesPerToken+rep.StageReports[1].KVBytesPerToken != 16*2*8*64*2 {
				t.Fatalf("stage KV bytes/token sum = %d + %d, want %d",
					rep.StageReports[0].KVBytesPerToken, rep.StageReports[1].KVBytesPerToken, 16*2*8*64*2)
			}
		})
	}
}
