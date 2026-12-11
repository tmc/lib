package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/fabric/nvl72"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestPartitionReportIKETAndGreenContextIntegration(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	rep, frameRGB, err := RunPartitionedMegakernel(ctx, PartitionConfig{
		Mode:        "simulate",
		TargetArch:  "sm_121a",
		TrainSMs:    36,
		ServeSMs:    8,
		SimSMs:      4,
		TrainSteps:  8,
		ServeTokens: 8,
		SimFrames:   4,
	})
	if err != nil {
		t.Fatalf("RunPartitionedMegakernel: %v", err)
	}
	if !rep.IKETDAGVerified {
		t.Errorf("IKETDAGVerified = false, want true")
	}
	if rep.IKETCriticalPathNs == 0 {
		t.Errorf("IKETCriticalPathNs = 0, want > 0")
	}
	if rep.RecommendedSplit == "" || rep.BottleneckRole == "" || rep.RebalanceReason == "" {
		t.Errorf("missing IKET role rebalance fields: split=%q role=%q reason=%q",
			rep.RecommendedSplit, rep.BottleneckRole, rep.RebalanceReason)
	}
	if rep.PerfettoFlowBytes <= 0 || rep.PerfettoProtoBytes <= 0 {
		t.Errorf("PerfettoFlowBytes=%d PerfettoProtoBytes=%d, want both > 0",
			rep.PerfettoFlowBytes, rep.PerfettoProtoBytes)
	}
	if !rep.GreenSMIsolated {
		t.Errorf("GreenSMIsolated = false, want true")
	}

	h := NewPartitionDashboardHandler(rep, frameRGB)
	for _, ep := range []string{"/trace.pftrace", "/trace.flow.json"} {
		req := httptest.NewRequest(http.MethodGet, ep, nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Errorf("GET %s status = %d, want 200", ep, rec.Code)
		}
		if rec.Body.Len() == 0 {
			t.Errorf("GET %s returned empty body", ep)
		}
	}
}

func TestVerifyDecoderLayerIKETHostEmu(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	rep, pfBytes, err := VerifyDecoderLayerIKET(ctx, nil, 16, 16, 4)
	if err != nil {
		t.Fatalf("VerifyDecoderLayerIKET: %v", err)
	}
	if rep.DAGViolations != 0 {
		t.Errorf("DAGViolations = %d, want 0", rep.DAGViolations)
	}
	if rep.CriticalPathNs == 0 || len(rep.CriticalPathStages) != 6 {
		t.Errorf("CriticalPathNs=%d stages=%v, want >0 and 6 stages", rep.CriticalPathNs, rep.CriticalPathStages)
	}
	if len(pfBytes) == 0 || rep.PerfettoProtoBytes != len(pfBytes) {
		t.Errorf("PerfettoProtoBytes=%d len(pfBytes)=%d, want non-empty match", rep.PerfettoProtoBytes, len(pfBytes))
	}
	if len(rep.Output) != 4*16 {
		t.Errorf("len(Output) = %d, want %d", len(rep.Output), 4*16)
	}
}

func TestVerifyAsyncTMAPipelineRingIKET(t *testing.T) {
	analysis, violations, err := VerifyAsyncTMAPipelineRingIKET(4, 3, 12, 120, 40, 200)
	if err != nil {
		t.Fatalf("VerifyAsyncTMAPipelineRingIKET: %v", err)
	}
	if violations != 0 || analysis.Violations != 0 {
		t.Errorf("violations=%d analysis.Violations=%d, want 0", violations, analysis.Violations)
	}
	if analysis.NumStages != 3 || analysis.TotalConsumerMMANs == 0 {
		t.Errorf("unexpected pipeline analysis: %+v", analysis)
	}
}

func TestCompareGraphReplayJitterABBA(t *testing.T) {
	rep, err := CompareGraphReplayJitterABBA(
		3,
		map[string]uint64{"rmsnorm": 110, "qkv": 240, "attn": 310},
		map[string]uint64{"rmsnorm": 160, "qkv": 320, "attn": 410},
	)
	if err != nil {
		t.Fatalf("CompareGraphReplayJitterABBA: %v", err)
	}
	if rep.Pairs != 6 || len(rep.Schedule) != 12 {
		t.Errorf("Pairs=%d len(Schedule)=%d, want 6 and 12", rep.Pairs, len(rep.Schedule))
	}
	if len(rep.Regions) != 3 {
		t.Fatalf("len(Regions) = %d, want 3", len(rep.Regions))
	}
	for _, r := range rep.Regions {
		if !(r.MedianANs < r.MedianBNs) {
			t.Errorf("region %s: MedianANs (%f) not < MedianBNs (%f)", r.Region, r.MedianANs, r.MedianBNs)
		}
		if r.SignWinsA != 6 || r.SignWinsB != 0 {
			t.Errorf("region %s: SignWinsA=%d SignWinsB=%d, want 6 and 0", r.Region, r.SignWinsA, r.SignWinsB)
		}
	}
}

func TestPlanUnicastTMARingAndDeviceAllReduce(t *testing.T) {
	plan, src, err := PlanUnicastTMARing("sm_121a", 3, 64, 64, 2, 128)
	if err != nil {
		t.Fatalf("PlanUnicastTMARing(sm_121a): %v", err)
	}
	if plan.Config().SharedBytes() <= 0 {
		t.Errorf("SharedBytes = %d, want > 0", plan.Config().SharedBytes())
	}
	if !strings.Contains(src, "mk_tma_unicast_ring_stage") {
		t.Errorf("generated CUDA source missing function name")
	}

	mm121, err := PlanDeviceAllReduce("sm_121a", 2, 0, 1024, nvl72.PrecBF16x2)
	if err != nil {
		t.Fatalf("PlanDeviceAllReduce(sm_121a): %v", err)
	}
	if mm121.UsesHardwareMultimem() {
		t.Errorf("sm_121a plan UsesHardwareMultimem() = true, want false (P2P fallback)")
	}

	mm100, err := PlanDeviceAllReduce("sm_100a", 4, 0, 1024, nvl72.PrecBF16x2)
	if err != nil {
		t.Fatalf("PlanDeviceAllReduce(sm_100a): %v", err)
	}
	if !mm100.UsesHardwareMultimem() || !strings.Contains(mm100.LDReduceInstruction(), "multimem.ld_reduce") {
		t.Errorf("sm_100a plan UsesHardwareMultimem()=%v inst=%q, want true and multimem.ld_reduce",
			mm100.UsesHardwareMultimem(), mm100.LDReduceInstruction())
	}

	fullP2P := [][]cuda.PeerLink{
		{{}, {CanAccessPeer: true}},
		{{CanAccessPeer: true}, {}},
	}
	noP2P := [][]cuda.PeerLink{
		{{}, {CanAccessPeer: false}},
		{{CanAccessPeer: true}, {}},
	}
	capsYes := &cuda.DeviceCaps{MulticastSupported: true}
	capsNo := &cuda.DeviceCaps{MulticastSupported: false}

	if !canUseNVSwitchMulticast("sm_100a", capsYes, fullP2P) {
		t.Errorf("canUseNVSwitchMulticast(sm_100a, MulticastSupported=true, fullP2P) = false, want true")
	}
	if canUseNVSwitchMulticast("sm_100a", capsNo, fullP2P) {
		t.Errorf("canUseNVSwitchMulticast(sm_100a, MulticastSupported=false, fullP2P) = true, want false")
	}
	if canUseNVSwitchMulticast("sm_100a", capsYes, noP2P) {
		t.Errorf("canUseNVSwitchMulticast(sm_100a, MulticastSupported=true, noP2P) = true, want false")
	}
	if canUseNVSwitchMulticast("sm_80", capsYes, fullP2P) {
		t.Errorf("canUseNVSwitchMulticast(sm_80, MulticastSupported=true, fullP2P) = true, want false (no compile-time multimem)")
	}
}

func TestInspectZeroCopyCheckpointAndAutotunePTX(t *testing.T) {
	tmpDir := t.TempDir()
	stPath := filepath.Join(tmpDir, "weights.safetensors")

	hdrMap := map[string]any{
		"model.embed_tokens.weight": map[string]any{
			"dtype":        "BF16",
			"shape":        []int{16, 8},
			"data_offsets": []int{0, 256},
		},
	}
	hdrJSON, err := json.Marshal(hdrMap)
	if err != nil {
		t.Fatalf("marshal safetensors header: %v", err)
	}
	for len(hdrJSON)%8 != 0 {
		hdrJSON = append(hdrJSON, ' ')
	}
	var fileBuf []byte
	var lenBytes [8]byte
	binary.LittleEndian.PutUint64(lenBytes[:], uint64(len(hdrJSON)))
	fileBuf = append(fileBuf, lenBytes[:]...)
	fileBuf = append(fileBuf, hdrJSON...)
	fileBuf = append(fileBuf, make([]byte, 256)...)
	if err := os.WriteFile(stPath, fileBuf, 0o644); err != nil {
		t.Fatalf("write safetensors file: %v", err)
	}

	layoutRep, headers, err := InspectZeroCopyCheckpoint(stPath)
	if err != nil {
		t.Fatalf("InspectZeroCopyCheckpoint: %v", err)
	}
	if len(layoutRep.Tensors) != 1 || len(headers) != 1 {
		t.Fatalf("tensors=%d headers=%d, want 1 and 1", len(layoutRep.Tensors), len(headers))
	}
	if headers[0].Name != "model.embed_tokens.weight" || headers[0].DType != DTypeBF16 {
		t.Errorf("unexpected header: %+v", headers[0])
	}

	best, all, err := AutotunePersistentKernelPTX("mk_partitioned_megakernel", mkPrimaryPartitionPTX, "sm_121a", 128, nil)
	if err != nil {
		t.Fatalf("AutotunePersistentKernelPTX: %v", err)
	}
	if len(all) != 3 || best.Candidate.Name == "" {
		t.Errorf("len(all)=%d best=%+v, want 3 candidates and non-empty best", len(all), best)
	}
}

func TestVerifyCUDAMegaCooperativeDecodeHostEmu(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	sum, err := VerifyCUDAMegaCooperativeDecode(ctx, 2)
	if err != nil {
		t.Fatalf("VerifyCUDAMegaCooperativeDecode(batchM=2): %v", err)
	}
	if sum.IKETViolations != 0 {
		t.Errorf("IKETViolations = %d, want 0", sum.IKETViolations)
	}
	if sum.MaxAbsLogitDiff > 1e-4 {
		t.Errorf("MaxAbsLogitDiff = %g, want <= 1e-4", sum.MaxAbsLogitDiff)
	}
	if len(sum.Tokens) != 2 {
		t.Errorf("len(Tokens) = %d, want 2", len(sum.Tokens))
	}
}

func TestVerifyDecoderLayerIKETNative(t *testing.T) {
	if os.Getenv("MK_NATIVE_TEST") != "1" {
		t.Skip("native qualification pending: MK_NATIVE_TEST=1 required")
	}
	if err := requireMKNativeLock(os.Getenv, "MK_NATIVE_TEST"); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	defer dev.Close()

	rep, pfBytes, err := VerifyDecoderLayerIKET(ctx, dev, 32, 32, 4)
	if err != nil {
		t.Fatalf("VerifyDecoderLayerIKET(native): %v", err)
	}
	if rep.DAGViolations != 0 {
		t.Errorf("native DAGViolations = %d, want 0", rep.DAGViolations)
	}
	if len(pfBytes) == 0 {
		t.Errorf("native Perfetto .pftrace bytes empty")
	}
}
