package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

func TestDisaggHandoffCompressionAndWindowPruning(t *testing.T) {
	topo, err := defaultDisaggTopology()
	if err != nil {
		t.Fatalf("defaultDisaggTopology: %v", err)
	}
	topo.SlidingWindow = 512
	topo.GlobalAttnEveryN = 4
	topo.Layers = nil
	topo.PopulateLayers()

	const (
		promptLen = 4096
		draftK    = 3
		genTokens = 16
	)

	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32((i*31+19)%(topo.VocabSize-2)) + 1
	}

	pw, err := NewPrefillWorker("pw-0", topo, draftK, genTokens)
	if err != nil {
		t.Fatalf("NewPrefillWorker: %v", err)
	}

	payload, _, _, err := pw.RunPrefill("req-compress", prompt)
	if err != nil {
		t.Fatalf("RunPrefill: %v", err)
	}

	if err := payload.VerifyChecksum(); err != nil {
		t.Fatalf("VerifyChecksum failed on valid payload: %v", err)
	}

	// Verify sliding window pruning (4096 -> 512 rows) and MXFP8 full-layer compression.
	slidingCount := 0
	fullCount := 0
	kvStride := topo.NumKeyValueHeads * topo.HeadDim
	for _, slice := range payload.Layers {
		switch slice.AttnKind {
		case AttnSliding:
			slidingCount++
			if slice.TransferredRows != 512 {
				t.Errorf("sliding layer %d TransferredRows = %d, want 512 (pruned from %d)",
					slice.LayerIndex, slice.TransferredRows, promptLen)
			}
			if len(slice.RingSlots) != 512 || len(slice.SlotPosTags) != 512 {
				t.Errorf("sliding layer %d slot/tag len = (%d, %d), want 512",
					slice.LayerIndex, len(slice.RingSlots), len(slice.SlotPosTags))
			}
			// Verify active ring positions are [4096-512 .. 4095].
			if slice.SlotPosTags[0] != promptLen-512 || slice.SlotPosTags[511] != promptLen-1 {
				t.Errorf("sliding layer %d active pos tags = [%d .. %d], want [%d .. %d]",
					slice.LayerIndex, slice.SlotPosTags[0], slice.SlotPosTags[511], promptLen-512, promptLen-1)
			}
		case AttnFull:
			fullCount++
			if slice.TransferredRows != promptLen {
				t.Errorf("full layer %d TransferredRows = %d, want %d", slice.LayerIndex, slice.TransferredRows, promptLen)
			}
			if slice.DType != DTypeMXFP8 {
				t.Errorf("full layer %d DType = %q, want %q", slice.LayerIndex, slice.DType, DTypeMXFP8)
			}
			wantElems := promptLen * kvStride
			wantBlocks := wantElems / 32
			if len(slice.FullKData) != wantElems || len(slice.FullVData) != wantElems {
				t.Errorf("full layer %d MXFP8 data len = (%d, %d), want %d",
					slice.LayerIndex, len(slice.FullKData), len(slice.FullVData), wantElems)
			}
			if len(slice.FullKScales) != wantBlocks || len(slice.FullVScales) != wantBlocks {
				t.Errorf("full layer %d MXFP8 scale len = (%d, %d), want %d",
					slice.LayerIndex, len(slice.FullKScales), len(slice.FullVScales), wantBlocks)
			}
		}
	}
	if slidingCount != 3 || fullCount != 1 {
		t.Fatalf("layer counts sliding=%d full=%d, want 3 and 1", slidingCount, fullCount)
	}

	// Verify >75% wire byte savings vs naive full BF16 KV transfer.
	if payload.SavingsRatio <= 0.75 {
		t.Errorf("SavingsRatio = %.4f (%.2f%%), want > 0.75 (RawBF16=%d, Transferred=%d)",
			payload.SavingsRatio, payload.SavingsRatio*100.0, payload.RawBF16KVBytes, payload.TransferredBytes)
	}
	if payload.CompressionFactor < 4.0 {
		t.Errorf("CompressionFactor = %.2fx, want >= 4.0x", payload.CompressionFactor)
	}

	wireBytes, err := SerializeHandoffWire(payload)
	if err != nil {
		t.Fatalf("SerializeHandoffWire: %v", err)
	}
	if len(wireBytes) == 0 {
		t.Fatal("expected non-empty serialized wire bytes")
	}

	// Must-fail integrity controls: corrupting any part of the payload must be rejected by UnpackDisaggHandoff.
	t.Run("reject_corrupted_sliding_kv", func(t *testing.T) {
		orig := payload.Layers[0].RingKBF16[10]
		payload.Layers[0].RingKBF16[10] ^= 0x0100
		defer func() { payload.Layers[0].RingKBF16[10] = orig }()

		if _, _, _, err := UnpackDisaggHandoff(payload, topo, draftK, genTokens); err == nil {
			t.Fatal("expected UnpackDisaggHandoff to reject corrupted sliding-ring KV payload")
		}
	})

	t.Run("reject_corrupted_mxfp8_full_kv", func(t *testing.T) {
		fullLayerIdx := len(payload.Layers) - 1
		orig := payload.Layers[fullLayerIdx].FullKData[42]
		payload.Layers[fullLayerIdx].FullKData[42] ^= 0x04
		defer func() { payload.Layers[fullLayerIdx].FullKData[42] = orig }()

		if _, _, _, err := UnpackDisaggHandoff(payload, topo, draftK, genTokens); err == nil {
			t.Fatal("expected UnpackDisaggHandoff to reject corrupted MXFP8 full-attention KV payload")
		}
	})

	t.Run("reject_corrupted_tap_vector", func(t *testing.T) {
		orig := payload.TapVectorsBF16[5]
		payload.TapVectorsBF16[5] ^= 0x0080
		defer func() { payload.TapVectorsBF16[5] = orig }()

		if _, _, _, err := UnpackDisaggHandoff(payload, topo, draftK, genTokens); err == nil {
			t.Fatal("expected UnpackDisaggHandoff to reject corrupted tap vector")
		}
	})
}

func TestDisaggPrefillToDecodeEquivalence(t *testing.T) {
	topo, err := defaultDisaggTopology()
	if err != nil {
		t.Fatalf("defaultDisaggTopology: %v", err)
	}
	topo.SlidingWindow = 256
	topo.Layers = nil
	topo.PopulateLayers()

	// Test both L < W and L > W (multi-wrap circular ring + MXFP8 full KV + 3-layer tap handoff).
	for _, promptLen := range []int{128, 1024} {
		t.Run(fmt.Sprintf("prompt_%d_win_%d", promptLen, topo.SlidingWindow), func(t *testing.T) {
			const (
				draftK    = 3
				genTokens = 16
			)
			prompt := make([]int32, promptLen)
			for i := range prompt {
				prompt[i] = int32((i*29+7)%(topo.VocabSize-2)) + 1
			}

			// 1. Disaggregated execution: PrefillWorker -> PackDisaggHandoff -> UnpackDisaggHandoff -> DecodeWorker.
			pw, err := NewPrefillWorker("pw-eq", topo, draftK, genTokens)
			if err != nil {
				t.Fatalf("NewPrefillWorker: %v", err)
			}
			payload, prefillCtrl, _, err := pw.RunPrefill("req-eq", prompt)
			if err != nil {
				t.Fatalf("RunPrefill: %v", err)
			}

			// Verify unpacked state matches post-prefill state before decode steps run.
			unpackedCtrl, firstTok, _, err := UnpackDisaggHandoff(payload, topo, draftK, genTokens)
			if err != nil {
				t.Fatalf("UnpackDisaggHandoff: %v", err)
			}
			if err := CompareControllersBitExact(prefillCtrl, unpackedCtrl); err != nil {
				t.Fatalf("post-prefill vs unpacked controller mismatch: %v", err)
			}
			if firstTok != payload.FirstToken {
				t.Fatalf("unpacked firstTok=%d != payload.FirstToken=%d", firstTok, payload.FirstToken)
			}

			dw, err := NewDecodeWorker("dw-eq", topo, draftK)
			if err != nil {
				t.Fatalf("NewDecodeWorker: %v", err)
			}
			disaggTokens, disaggCtrl, steps, accepted, proposed, _, err := dw.RunDecode(payload, genTokens)
			if err != nil {
				t.Fatalf("RunDecode: %v", err)
			}
			if len(disaggTokens) != genTokens {
				t.Fatalf("disagg generated %d tokens, want %d", len(disaggTokens), genTokens)
			}
			if steps == 0 || accepted == 0 || proposed == 0 {
				t.Fatalf("expected positive speculative steps=%d accepted=%d proposed=%d", steps, accepted, proposed)
			}

			// 2. Single colocated worker execution.
			colocatedTokens, colocatedCtrl, err := RunColocated(topo, prompt, genTokens, draftK)
			if err != nil {
				t.Fatalf("RunColocated: %v", err)
			}

			// 3. Verify bit-exact token sequence and final KV/tap controller state.
			if !equalInt32Slice(disaggTokens, colocatedTokens) {
				t.Fatalf("disaggregated tokens %v != colocated tokens %v", disaggTokens, colocatedTokens)
			}
			if err := CompareControllersBitExact(disaggCtrl, colocatedCtrl); err != nil {
				t.Fatalf("final disaggregated vs colocated controller state mismatch: %v", err)
			}
		})
	}
}

func TestDisaggCoordinatorConcurrencyAndCLI(t *testing.T) {
	topo, err := defaultDisaggTopology()
	if err != nil {
		t.Fatalf("defaultDisaggTopology: %v", err)
	}
	topo.SlidingWindow = 512
	topo.Layers = nil
	topo.PopulateLayers()

	// Compare NVLink 5 (1800 GB/s) vs RoCE/IB (50 GB/s = 400 Gbps) link modeling.
	nvlinkCoord, err := NewDisaggCoordinator(DisaggCoordinatorConfig{
		Topology:          topo,
		NumPrefillWorkers: 2,
		NumDecodeWorkers:  2,
		DraftK:            3,
		DefaultMaxNewToks: 12,
		LinkBandwidthGBs:  1800.0,
	})
	if err != nil {
		t.Fatalf("NewDisaggCoordinator(NVLink): %v", err)
	}
	defer func() {
		if err := nvlinkCoord.Close(); err != nil {
			t.Errorf("nvlinkCoord.Close: %v", err)
		}
	}()

	roceCoord, err := NewDisaggCoordinator(DisaggCoordinatorConfig{
		Topology:          topo,
		NumPrefillWorkers: 2,
		NumDecodeWorkers:  2,
		DraftK:            3,
		DefaultMaxNewToks: 12,
		LinkBandwidthGBs:  50.0,
	})
	if err != nil {
		t.Fatalf("NewDisaggCoordinator(RoCE): %v", err)
	}
	defer func() {
		if err := roceCoord.Close(); err != nil {
			t.Errorf("roceCoord.Close: %v", err)
		}
	}()

	prompt := make([]int32, 2048)
	for i := range prompt {
		prompt[i] = int32((i*17+5)%(topo.VocabSize-2)) + 1
	}

	nvResp, err := nvlinkCoord.Submit(context.Background(), DisaggRequest{
		RequestID:    "nvlink-req",
		PromptTokens: prompt,
		MaxNewTokens: 12,
	})
	if err != nil {
		t.Fatalf("nvlinkCoord.Submit: %v", err)
	}
	roceResp, err := roceCoord.Submit(context.Background(), DisaggRequest{
		RequestID:    "roce-req",
		PromptTokens: prompt,
		MaxNewTokens: 12,
	})
	if err != nil {
		t.Fatalf("roceCoord.Submit: %v", err)
	}

	if !equalInt32Slice(nvResp.GeneratedTokens, roceResp.GeneratedTokens) {
		t.Fatalf("NVLink vs RoCE token mismatch: %v != %v", nvResp.GeneratedTokens, roceResp.GeneratedTokens)
	}
	if roceResp.LinkTransferUs <= nvResp.LinkTransferUs*10.0 {
		t.Errorf("expected 50 GB/s RoCE transfer time (%.2f us) >> 1800 GB/s NVLink5 transfer time (%.2f us)",
			roceResp.LinkTransferUs, nvResp.LinkTransferUs)
	}

	// Test CLI text mode.
	var stdout, stderr bytes.Buffer
	code := run([]string{
		"disagg",
		"-preset", "small",
		"-prompt-len", "4096",
		"-gen-tokens", "16",
		"-requests", "8",
		"-link-gbs", "900",
	}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("mk disagg text exited %d: stderr=%s", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "ColocatedExactMatch=true") {
		t.Errorf("expected ColocatedExactMatch=true in CLI output, got:\n%s", stdout.String())
	}

	// Test CLI JSON mode.
	stdout.Reset()
	stderr.Reset()
	code = run([]string{
		"disagg",
		"-preset", "small",
		"-prompt-len", "4096",
		"-gen-tokens", "16",
		"-requests", "8",
		"-link-gbs", "900",
		"-json",
	}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("mk disagg -json exited %d: stderr=%s", code, stderr.String())
	}
	var rep DisaggCLIReport
	if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal DisaggCLIReport JSON: %v\nraw:\n%s", err, stdout.String())
	}
	if !rep.ColocatedExactMatch || !rep.ChecksumVerified {
		t.Errorf("CLI JSON report ColocatedExactMatch=%v ChecksumVerified=%v, want both true",
			rep.ColocatedExactMatch, rep.ChecksumVerified)
	}
	if rep.SavingsRatio <= 0.75 {
		t.Errorf("CLI JSON report SavingsRatio=%.4f, want > 0.75", rep.SavingsRatio)
	}
}
