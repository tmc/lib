package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"path/filepath"
	"strings"
	"testing"
)

func TestEGraphLoweringAndFusionRewrites(t *testing.T) {
	denseTopo := &Topology{
		HiddenSize:        512,
		IntermediateSize:  2048,
		NumLayers:         4,
		NumAttentionHeads: 8,
		NumKeyValueHeads:  2,
		HeadDim:           64,
		VocabSize:         8192,
		MaxSeqLen:         8192,
		RopeTheta:         10000.0,
		NormEps:           1e-5,
		DType:             DTypeMXFP8,
		Activation:        ActSiLU,
		SlidingWindow:     512,
		GlobalAttnEveryN:  2,
		Quant: &QuantSpec{
			Method:      "mxfp8",
			BlockSize:   32,
			DataFormat:  "e4m3",
			ScaleFormat: "ue8m0",
		},
	}
	denseTopo.PopulateLayers()

	moeTopo, err := PresetTopology("extended")
	if err != nil {
		t.Fatalf("PresetTopology(extended): %v", err)
	}

	requiredBaseOps := []string{
		OpRMSNorm,
		OpMatMul,
		OpQKNorm,
		OpRoPE,
		OpFlashDecode,
		OpVerifyMQA,
		OpSwiGLU,
		OpMoERoute,
		OpGroupedMoEGEMM,
		OpNVLinkDispatch,
		OpNVLSCombine,
		OpResidualAdd,
	}

	requiredFusedOps := []string{
		OpFusedRMSNormQKV,
		OpFusedGateUpSwiGLU,
		OpDualStreamOverlapMoEDispatch,
		OpLinkCompressedMXFP8Dispatch,
		OpSlidingRingTiledAttention,
	}

	requiredRules := []string{
		RuleFuseRMSNormQKV,
		RuleFuseGateUpSwiGLU,
		RuleDualStreamOverlapMoEDispatch,
		RuleLinkCompressedMXFP8Dispatch,
		RuleSlidingRingTiledAttention,
	}

	cases := []struct {
		name string
		topo *Topology
		ep   int
	}{
		{name: "dense_topology", topo: denseTopo, ep: 4},
		{name: "moe_topology", topo: moeTopo, ep: 4},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			opts := DefaultLoweringOptions(tc.ep, 4)
			leg, err := LowerTopologyToEGraph(tc.topo, opts)
			if err != nil {
				t.Fatalf("LowerTopologyToEGraph(%s): %v", tc.name, err)
			}

			for _, op := range requiredBaseOps {
				if !leg.HasOperator(op) {
					t.Errorf("%s: missing lowered base operator %q in e-graph", tc.name, op)
				}
				if len(leg.OperatorClasses[op]) == 0 {
					t.Errorf("%s: OperatorClasses[%q] is empty", tc.name, op)
				}
			}

			rep, err := ApplyMegakernelRewrites(leg)
			if err != nil {
				t.Fatalf("ApplyMegakernelRewrites(%s): %v", tc.name, err)
			}
			if rep.Merges <= 0 {
				t.Fatalf("%s: expected positive merges from equality saturation, got %d", tc.name, rep.Merges)
			}
			if rep.FinalNodes <= rep.InitialNodes {
				t.Fatalf("%s: expected node growth after rewrite saturation (%d -> %d)", tc.name, rep.InitialNodes, rep.FinalNodes)
			}

			appliedSet := make(map[string]bool, len(rep.AppliedRewrites))
			for _, r := range rep.AppliedRewrites {
				appliedSet[r] = true
			}
			for _, ruleName := range requiredRules {
				if !appliedSet[ruleName] {
					t.Errorf("%s: expected rewrite rule %q to fire, applied=%v", tc.name, ruleName, rep.AppliedRewrites)
				}
			}

			for _, fusedOp := range requiredFusedOps {
				if !leg.HasOperator(fusedOp) {
					t.Errorf("%s: expected fused operator %q in saturated e-graph", tc.name, fusedOp)
				}
			}
		})
	}
}

func TestBeamSearchExtractionAndDualStreamOverlap(t *testing.T) {
	topo, err := PresetTopology("extended")
	if err != nil {
		t.Fatalf("PresetTopology(extended): %v", err)
	}

	leg, err := LowerTopologyToEGraph(topo, DefaultLoweringOptions(4, 4))
	if err != nil {
		t.Fatalf("LowerTopologyToEGraph: %v", err)
	}
	if _, err := ApplyMegakernelRewrites(leg); err != nil {
		t.Fatalf("ApplyMegakernelRewrites: %v", err)
	}

	hw := HardwareRooflineParams{
		Arch:      "sm_103a",
		HBMGBs:    8000.0,
		NVLinkGBs: 1800.0,
		TFLOPS:    4500.0,
		BatchSize: 4,
		EPDegree:  4,
		SeqLen:    16384,
		BeamWidth: 8,
	}

	sched, err := SynthesizeOptimalSchedule(leg, hw)
	if err != nil {
		t.Fatalf("SynthesizeOptimalSchedule: %v", err)
	}

	if !sched.UsesDualStreamOverlap {
		t.Errorf("expected beam search to select %s under EP=4", OpDualStreamOverlapMoEDispatch)
	}
	if !sched.UsesLinkCompressedMXFP8 {
		t.Errorf("expected beam search to select %s under EP=4", OpLinkCompressedMXFP8Dispatch)
	}
	if !sched.UsesSlidingRingAttn {
		t.Errorf("expected beam search to select %s on sliding layers", OpSlidingRingTiledAttention)
	}

	selectedSet := make(map[string]bool)
	for _, op := range sched.SelectedOperators {
		selectedSet[op] = true
	}
	for _, wantOp := range []string{
		OpFusedRMSNormQKV,
		OpFusedGateUpSwiGLU,
		OpDualStreamOverlapMoEDispatch,
		OpLinkCompressedMXFP8Dispatch,
		OpSlidingRingTiledAttention,
	} {
		if !selectedSet[wantOp] {
			t.Errorf("SelectedOperators missing %q (got %v)", wantOp, sched.SelectedOperators)
		}
	}

	if sched.OverlappedHiddenUs <= 0 {
		t.Errorf("expected positive OverlappedHiddenUs from dual-stream overlap, got %.4f", sched.OverlappedHiddenUs)
	}
	if sched.LaunchOverheadSavingsUs <= 0 {
		t.Errorf("expected positive LaunchOverheadSavingsUs, got %.4f", sched.LaunchOverheadSavingsUs)
	}
	if sched.TotalLatencyUs >= sched.BaselineLatencyUs {
		t.Errorf("expected optimized latency (%.2f us) < baseline latency (%.2f us)",
			sched.TotalLatencyUs, sched.BaselineLatencyUs)
	}
	if sched.SpeedupFactor <= 1.0 {
		t.Errorf("expected SpeedupFactor > 1.0, got %.3f", sched.SpeedupFactor)
	}
}

func TestEGBundleRoundTripAndHotSwapRollback(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}

	// Build initial bundle V1 (EP=2, BatchSize=1)
	legV1, err := LowerTopologyToEGraph(topo, DefaultLoweringOptions(2, 1))
	if err != nil {
		t.Fatalf("LowerTopologyToEGraph V1: %v", err)
	}
	if _, err := ApplyMegakernelRewrites(legV1); err != nil {
		t.Fatalf("ApplyMegakernelRewrites V1: %v", err)
	}
	schedV1, err := SynthesizeOptimalSchedule(legV1, HardwareRooflineParams{
		Arch:      "sm_90a",
		Device:    "NVIDIA H200",
		BatchSize: 1,
		EPDegree:  2,
		BeamWidth: 4,
	})
	if err != nil {
		t.Fatalf("SynthesizeOptimalSchedule V1: %v", err)
	}
	bundleV1, err := BuildEGBundle(topo, schedV1)
	if err != nil {
		t.Fatalf("BuildEGBundle V1: %v", err)
	}

	rawV1, err := ExportEGBundle(bundleV1)
	if err != nil {
		t.Fatalf("ExportEGBundle V1: %v", err)
	}

	parsedV1, err := ParseEGBundle(rawV1)
	if err != nil {
		t.Fatalf("ParseEGBundle V1: %v", err)
	}
	if parsedV1.PayloadSHA256 != bundleV1.PayloadSHA256 {
		t.Fatalf("round-trip digest mismatch: got %s, want %s", parsedV1.PayloadSHA256, bundleV1.PayloadSHA256)
	}
	if len(parsedV1.TMADescriptors) != 2 {
		t.Fatalf("expected 2 TMA descriptors in bundle, got %d", len(parsedV1.TMADescriptors))
	}

	// Verify SHA-256 tamper rejection when payload is altered.
	tampered := bytes.Replace(rawV1, []byte(`"ep_degree": 2`), []byte(`"ep_degree": 4`), 1)
	if _, err := ParseEGBundle(tampered); !errors.Is(err, ErrEGBundleDigestMismatch) {
		t.Fatalf("expected ErrEGBundleDigestMismatch on tampered bundle, got %v", err)
	}

	// Build candidate bundle V2 (EP=4, BatchSize=4) for hot-swap.
	legV2, err := LowerTopologyToEGraph(topo, DefaultLoweringOptions(4, 4))
	if err != nil {
		t.Fatalf("LowerTopologyToEGraph V2: %v", err)
	}
	if _, err := ApplyMegakernelRewrites(legV2); err != nil {
		t.Fatalf("ApplyMegakernelRewrites V2: %v", err)
	}
	schedV2, err := SynthesizeOptimalSchedule(legV2, HardwareRooflineParams{
		Arch:      "sm_90a",
		Device:    "NVIDIA H200",
		BatchSize: 4,
		EPDegree:  4,
		BeamWidth: 8,
	})
	if err != nil {
		t.Fatalf("SynthesizeOptimalSchedule V2: %v", err)
	}
	bundleV2, err := BuildEGBundle(topo, schedV2)
	if err != nil {
		t.Fatalf("BuildEGBundle V2: %v", err)
	}

	table, err := NewHotSwapTable(parsedV1)
	if err != nil {
		t.Fatalf("NewHotSwapTable: %v", err)
	}

	if err := table.StageBundle(bundleV2); err != nil {
		t.Fatalf("StageBundle(V2): %v", err)
	}
	// Before step boundary commit, V1 must still be active.
	if table.ActiveBundle().PayloadSHA256 != parsedV1.PayloadSHA256 {
		t.Fatalf("expected V1 to remain active before step boundary commit")
	}
	if table.StagedBundle() == nil || table.StagedBundle().PayloadSHA256 != bundleV2.PayloadSHA256 {
		t.Fatalf("expected V2 to be staged before step boundary commit")
	}

	// Commit cleanly at step boundary (faultWord = 0).
	activeAfterCommit, err := table.CommitAtStepBoundary(0)
	if err != nil {
		t.Fatalf("CommitAtStepBoundary(0): %v", err)
	}
	if activeAfterCommit.PayloadSHA256 != bundleV2.PayloadSHA256 {
		t.Fatalf("expected V2 active after step boundary commit, got %s", activeAfterCommit.PayloadSHA256)
	}
	if table.SwapGeneration() != 2 {
		t.Fatalf("expected SwapGeneration=2, got %d", table.SwapGeneration())
	}

	// Simulate a sticky device fault word firing at the next step boundary -> automatic rollback to V1.
	const simulatedFault uint32 = 0xDEAD0001
	activeAfterFault, err := table.CommitAtStepBoundary(simulatedFault)
	if err != nil {
		t.Fatalf("CommitAtStepBoundary(fault): %v", err)
	}
	if activeAfterFault.PayloadSHA256 != parsedV1.PayloadSHA256 {
		t.Fatalf("expected automatic rollback to V1 on fault, got %s", activeAfterFault.PayloadSHA256)
	}
	if table.RollbackCount() != 1 {
		t.Fatalf("expected RollbackCount=1, got %d", table.RollbackCount())
	}
	if table.LastFaultCode() != simulatedFault {
		t.Fatalf("expected LastFaultCode=0x%x, got 0x%x", simulatedFault, table.LastFaultCode())
	}
}

func TestOptimizeCLI(t *testing.T) {
	outFile := filepath.Join(t.TempDir(), "extended_sm103a.egbundle")

	var stdout, stderr bytes.Buffer
	code := run([]string{
		"optimize",
		"-preset", "extended",
		"-arch", "sm_90a",
		"-device", "NVIDIA H200",
		"-beam", "8",
		"-ep", "4",
		"-out", outFile,
	}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("mk optimize exited %d, stderr=%s", code, stderr.String())
	}

	text := stdout.String()
	for _, want := range []string{
		"E-Graph Megakernel Optimization (arch=sm_90a, beam=8, ep=4",
		OpFusedRMSNormQKV,
		OpFusedGateUpSwiGLU,
		OpDualStreamOverlapMoEDispatch,
		OpLinkCompressedMXFP8Dispatch,
		OpSlidingRingTiledAttention,
		"Baseline Latency",
		"Optimized Latency",
		"EGBundle Digest",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("mk optimize output missing %q:\n%s", want, text)
		}
	}

	// Also verify -json output.
	stdout.Reset()
	stderr.Reset()
	code = run([]string{
		"optimize",
		"-preset", "extended",
		"-arch", "sm_90a",
		"-device", "NVIDIA H200",
		"-beam", "8",
		"-ep", "4",
		"-json",
	}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("mk optimize -json exited %d, stderr=%s", code, stderr.String())
	}

	var parsed OptimizeOutput
	if err := json.Unmarshal(stdout.Bytes(), &parsed); err != nil {
		t.Fatalf("unmarshal optimize json: %v", err)
	}
	if parsed.BundleDigest == "" {
		t.Errorf("expected non-empty bundle_digest in JSON output")
	}
	if parsed.Schedule == nil || parsed.Schedule.TotalLatencyUs >= parsed.Schedule.BaselineLatencyUs {
		t.Errorf("expected schedule latency reduction in JSON output")
	}
}
