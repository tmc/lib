package afmoe

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

func TestAfmoeNVLinkTopologyDiscovery(t *testing.T) {
	// 1. Verify embedded CUDA source and kernel symbol resolution.
	src := AfmoeNVLinkEPCUDASource()
	for _, wantSym := range []string{
		"afmoe_ep4_nvlink_dispatch_bf16",
		"afmoe_ep4_nvlink_dispatch_mxfp8",
		"afmoe_ep4_nvlink_combine_bf16",
		"afmoe_nvls_multimem_allreduce_bf16",
		"multimem.ld_reduce.global.add.v4.bf16x2",
		"multimem.st.global.v4.bf16x2",
	} {
		if !strings.Contains(src, wantSym) {
			t.Errorf("afmoe_nvlink_ep.cu missing expected symbol/instruction %q", wantSym)
		}
	}

	var lookedUp []string
	kernels, err := ResolveAfmoeNVLinkEPKernels(func(name string) (driver.Function, error) {
		lookedUp = append(lookedUp, name)
		return driver.Function(len(lookedUp)), nil
	})
	if err != nil {
		t.Fatalf("ResolveAfmoeNVLinkEPKernels: %v", err)
	}
	if !slices.Equal(lookedUp, AfmoeNVLinkEPKernelNames()) {
		t.Fatalf("looked up %v, want %v", lookedUp, AfmoeNVLinkEPKernelNames())
	}
	if kernels.DispatchBF16 == 0 || kernels.DispatchMXFP8 == 0 || kernels.CombineBF16 == 0 || kernels.NVLSMultimemAllReduce == 0 {
		t.Fatalf("unexpected zero kernel function handle: %+v", kernels)
	}

	// 2. 1-GPU Loopback configuration.
	loopbackTopo, err := DiscoverAfmoeNVLinkTopology(1, "")
	if err != nil {
		t.Fatalf("DiscoverAfmoeNVLinkTopology(1): %v", err)
	}
	if loopbackTopo.TransportMode != NVLinkTransportLoopback {
		t.Errorf("1-GPU transport = %q, want %q", loopbackTopo.TransportMode, NVLinkTransportLoopback)
	}
	if loopbackTopo.IMEXAvailable || loopbackTopo.NVLSMulticastSupported {
		t.Errorf("1-GPU loopback unexpectedly enabled IMEX/NVLS: %+v", loopbackTopo)
	}
	if !loopbackTopo.CanPeerAccess(0, 0) || loopbackTopo.CanPeerAccess(0, 1) {
		t.Errorf("1-GPU peer access matrix unexpected: %+v", loopbackTopo.PeerAccessMatrix)
	}

	// 3. 4-GPU NVLink P2P configuration (without IMEX channel nodes).
	emptyIMEXDir := t.TempDir()
	p2pTopo, err := DiscoverAfmoeNVLinkTopology(4, emptyIMEXDir)
	if err != nil {
		t.Fatalf("DiscoverAfmoeNVLinkTopology(4, empty): %v", err)
	}
	if p2pTopo.TransportMode != NVLinkTransportP2P {
		t.Errorf("4-GPU without IMEX transport = %q, want %q", p2pTopo.TransportMode, NVLinkTransportP2P)
	}
	if p2pTopo.PerGPUBandwidthGBps != afmoeNVLink4BandwidthGBps {
		t.Errorf("4-GPU P2P bandwidth = %v, want %v", p2pTopo.PerGPUBandwidthGBps, afmoeNVLink4BandwidthGBps)
	}
	for r := range afmoeEP4Degree {
		for p := range afmoeEP4Degree {
			if !p2pTopo.CanPeerAccess(r, p) {
				t.Errorf("4-GPU P2P peer access [%d][%d] = false, want true", r, p)
			}
		}
	}

	// 4. 4-GPU and 72-GPU NVL72 configurations with synthetic IMEX devfs nodes.
	imexDir := t.TempDir()
	for ch := range 4 {
		chPath := filepath.Join(imexDir, fmt.Sprintf("channel%d", ch))
		if err := os.WriteFile(chPath, []byte("imex-ok\n"), 0o600); err != nil {
			t.Fatalf("create synthetic IMEX channel: %v", err)
		}
	}
	nvlsTopo4, err := DiscoverAfmoeNVLinkTopology(4, imexDir)
	if err != nil {
		t.Fatalf("DiscoverAfmoeNVLinkTopology(4, imexDir): %v", err)
	}
	if !nvlsTopo4.IMEXAvailable || !nvlsTopo4.NVLSMulticastSupported || len(nvlsTopo4.IMEXChannels) != 4 {
		t.Fatalf("4-GPU IMEX topology mismatch: %+v", nvlsTopo4)
	}
	if nvlsTopo4.TransportMode != NVLinkTransportNVLSMulticast {
		t.Errorf("4-GPU with IMEX transport = %q, want %q", nvlsTopo4.TransportMode, NVLinkTransportNVLSMulticast)
	}
	if nvlsTopo4.PerGPUBandwidthGBps != afmoeNVLink5BandwidthGBps {
		t.Errorf("4-GPU with IMEX bandwidth = %v, want %v", nvlsTopo4.PerGPUBandwidthGBps, afmoeNVLink5BandwidthGBps)
	}

	nvl72Topo, err := DiscoverAfmoeNVLinkTopology(72, imexDir)
	if err != nil {
		t.Fatalf("DiscoverAfmoeNVLinkTopology(72, imexDir): %v", err)
	}
	if !nvl72Topo.MultiNodeNVL72 || nvl72Topo.TransportMode != NVLinkTransportNVLSMulticast || nvl72Topo.NVLinkGeneration != 5 {
		t.Errorf("72-GPU NVL72 topology mismatch: %+v", nvl72Topo)
	}
	if nvl72Topo.AggregateFabricBWGBps != 4*afmoeNVLink5BandwidthGBps {
		t.Errorf("EP=4 aggregate fabric BW = %v, want %v", nvl72Topo.AggregateFabricBWGBps, 4*afmoeNVLink5BandwidthGBps)
	}

	// 5. Verify symmetric CUDA-graph device arena layout alignment & monotonically increasing offsets.
	for _, compressed := range []bool{false, true} {
		layout, err := ComputeAfmoeEP4DeviceArenaLayout(16, 2048, 8, compressed)
		if err != nil {
			t.Fatalf("ComputeAfmoeEP4DeviceArenaLayout(compressed=%v): %v", compressed, err)
		}
		offsets := []int64{
			layout.RecvTokensOffset,
			layout.RecvMetaOffset,
			layout.RecvCountsOffset,
			layout.DispatchSlotsOffset,
			layout.ExpertOutOffset,
			layout.BarrierOffset,
			layout.FaultOffset,
			layout.TotalBytes,
		}
		for i, off := range offsets {
			if off%afmoeArenaAlignBytes != 0 {
				t.Errorf("compressed=%v offset[%d]=%d not %d-byte aligned", compressed, i, off, afmoeArenaAlignBytes)
			}
			if i > 0 && off <= offsets[i-1] {
				t.Errorf("compressed=%v offset[%d]=%d not strictly greater than offset[%d]=%d", compressed, i, off, i-1, offsets[i-1])
			}
		}
	}
}

func TestAfmoeEP4NVLinkDispatchAndCombineBF16(t *testing.T) {
	const (
		tokensPerRank = 3
		totalTokens   = afmoeEP4Degree * tokensPerRank
		hidden        = 64
		intermediate  = 32
		numExperts    = 128
		topK          = 8
		eps           = float32(1e-20)
		routeScale    = float32(2.826)
	)

	// Deterministic synthetic weights and activations rounded to BF16.
	makeDetSlice := func(n int, seed int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range n {
			v := float32(math.Sin(float64(i*17+seed*31))) * scale
			out[i] = afmoeBF16(v)
		}
		return out
	}

	xAll := makeDetSlice(totalTokens*hidden, 1, 0.5)
	residualAll := makeDetSlice(totalTokens*hidden, 2, 0.25)
	router := makeDetSlice(numExperts*hidden, 3, 0.3)
	bias := makeDetSlice(numExperts, 4, 0.05)
	sharedGate := makeDetSlice(intermediate*hidden, 5, 0.2)
	sharedUp := makeDetSlice(intermediate*hidden, 6, 0.2)
	sharedDown := makeDetSlice(hidden*intermediate, 7, 0.2)

	expertGate := make([][]float32, numExperts)
	expertUp := make([][]float32, numExperts)
	expertDown := make([][]float32, numExperts)
	allExperts := make([]afmoeExpertFullF32, numExperts)
	for e := range numExperts {
		expertGate[e] = makeDetSlice(intermediate*hidden, 100+e*3, 0.15)
		expertUp[e] = makeDetSlice(intermediate*hidden, 101+e*3, 0.15)
		expertDown[e] = makeDetSlice(hidden*intermediate, 102+e*3, 0.15)
		allExperts[e] = afmoeExpertFullF32{
			GateProj: expertGate[e],
			UpProj:   expertUp[e],
			DownProj: expertDown[e],
			Hidden:   hidden,
			Inter:    intermediate,
		}
	}
	sharedExpert := afmoeExpertFullF32{
		GateProj: sharedGate,
		UpProj:   sharedUp,
		DownProj: sharedDown,
		Hidden:   hidden,
		Inter:    intermediate,
	}

	// Single-GPU full MoE layer host reference.
	wantSingleGPU, err := afmoeMoEFullLayerHost(
		xAll, router, bias, sharedGate, sharedUp, sharedDown,
		expertGate, expertUp, expertDown,
		residualAll,
		totalTokens, hidden, intermediate, topK,
		true, eps, routeScale, false,
	)
	if err != nil {
		t.Fatalf("afmoeMoEFullLayerHost: %v", err)
	}

	// Partition experts across the 4 EP ranks (32 experts per rank).
	rankExperts, err := PartitionExpertsEP4(allExperts)
	if err != nil {
		t.Fatalf("PartitionExpertsEP4: %v", err)
	}

	// Prepare per-rank tokens, routing decisions, shared expert outputs, and residuals.
	var (
		rankTokens    [afmoeEP4Degree][][]float32
		rankTopIdx    [afmoeEP4Degree][][]int
		rankTopWeight [afmoeEP4Degree][][]float32
		rankSharedOut [afmoeEP4Degree][][]float32
		rankResidual  [afmoeEP4Degree][][]float32
	)

	for r := range afmoeEP4Degree {
		rankTokens[r] = make([][]float32, tokensPerRank)
		rankTopIdx[r] = make([][]int, tokensPerRank)
		rankTopWeight[r] = make([][]float32, tokensPerRank)
		rankSharedOut[r] = make([][]float32, tokensPerRank)
		rankResidual[r] = make([][]float32, tokensPerRank)

		for m := range tokensPerRank {
			globalTok := r*tokensPerRank + m
			tokRow := xAll[globalTok*hidden : (globalTok+1)*hidden]
			resRow := residualAll[globalTok*hidden : (globalTok+1)*hidden]
			rankTokens[r][m] = tokRow
			rankResidual[r][m] = resRow

			logits := make([]float32, numExperts)
			for e := range numExperts {
				rRow := router[e*hidden : (e+1)*hidden]
				var sum float32
				for c := range hidden {
					sum += afmoeBF16(rRow[c]) * afmoeBF16(tokRow[c])
				}
				logits[e] = afmoeBF16(sum)
			}
			ids, weights, err := afmoeRoute(logits, bias, topK, true, eps, routeScale)
			if err != nil {
				t.Fatalf("afmoeRoute rank %d token %d: %v", r, m, err)
			}
			rankTopIdx[r][m] = ids
			rankTopWeight[r][m] = weights

			sOut, err := sharedExpert.forwardBF16(tokRow)
			if err != nil {
				t.Fatalf("sharedExpert.forwardBF16: %v", err)
			}
			rankSharedOut[r][m] = sOut
		}
	}

	var fault int32
	disp, err := ExecuteEP4NVLinkDispatchBF16(rankTokens, rankTopIdx, rankTopWeight, hidden, topK, totalTokens*topK, &fault)
	if err != nil {
		t.Fatalf("ExecuteEP4NVLinkDispatchBF16: %v", err)
	}
	if fault != 0 {
		t.Fatalf("unexpected fault=%d after BF16 dispatch", fault)
	}

	peerExpertOut, err := EvaluateEP4RankLocalExperts(disp, rankExperts, &fault)
	if err != nil {
		t.Fatalf("EvaluateEP4RankLocalExperts: %v", err)
	}

	combinedRanks, err := ExecuteEP4NVLinkCombineBF16(
		peerExpertOut,
		rankTopIdx,
		rankTopWeight,
		disp.DispatchDstSlots,
		rankSharedOut,
		rankResidual,
		1.0, // shared_out is unscaled in AFMoE; route_scale was applied in afmoeRoute
		hidden,
		topK,
		false,
		&fault,
	)
	if err != nil {
		t.Fatalf("ExecuteEP4NVLinkCombineBF16: %v", err)
	}
	if fault != 0 {
		t.Fatalf("unexpected fault=%d after BF16 combine", fault)
	}

	for r := range afmoeEP4Degree {
		for m := range tokensPerRank {
			globalTok := r*tokensPerRank + m
			gotRow := combinedRanks[r][m]
			wantRow := wantSingleGPU[globalTok*hidden : (globalTok+1)*hidden]
			if !slices.Equal(gotRow, wantRow) {
				t.Fatalf("rank %d token %d (global %d) mismatch:\ngot:  %v\nwant: %v", r, m, globalTok, gotRow[:8], wantRow[:8])
			}
		}
	}
}

func TestAfmoeEP4NVLinkDispatchMXFP8Compression(t *testing.T) {
	const (
		tokensPerRank = 4
		totalTokens   = afmoeEP4Degree * tokensPerRank
		hidden        = 128
		intermediate  = 64
		numExperts    = 128
		topK          = 8
	)

	makeDetSlice := func(n int, seed int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range n {
			v := float32(math.Cos(float64(i*13+seed*29))) * scale
			out[i] = afmoeBF16(v)
		}
		return out
	}

	allExperts := make([]afmoeExpertFullF32, numExperts)
	for e := range numExperts {
		allExperts[e] = afmoeExpertFullF32{
			GateProj: makeDetSlice(intermediate*hidden, 200+e*3, 0.2),
			UpProj:   makeDetSlice(intermediate*hidden, 201+e*3, 0.2),
			DownProj: makeDetSlice(hidden*intermediate, 202+e*3, 0.2),
			Hidden:   hidden,
			Inter:    intermediate,
		}
	}
	rankExperts, err := PartitionExpertsEP4(allExperts)
	if err != nil {
		t.Fatalf("PartitionExpertsEP4: %v", err)
	}

	var (
		rankTokens    [afmoeEP4Degree][][]float32
		rankTopIdx    [afmoeEP4Degree][][]int
		rankTopWeight [afmoeEP4Degree][][]float32
		rankSharedOut [afmoeEP4Degree][][]float32
		rankResidual  [afmoeEP4Degree][][]float32
	)
	for r := range afmoeEP4Degree {
		rankTokens[r] = make([][]float32, tokensPerRank)
		rankTopIdx[r] = make([][]int, tokensPerRank)
		rankTopWeight[r] = make([][]float32, tokensPerRank)
		rankSharedOut[r] = make([][]float32, tokensPerRank)
		rankResidual[r] = make([][]float32, tokensPerRank)
		for m := range tokensPerRank {
			rankTokens[r][m] = makeDetSlice(hidden, 50+r*10+m, 1.25)
			rankSharedOut[r][m] = makeDetSlice(hidden, 90+r*10+m, 0.3)
			rankResidual[r][m] = makeDetSlice(hidden, 130+r*10+m, 0.2)
			ids := make([]int, topK)
			weights := make([]float32, topK)
			for s := range topK {
				ids[s] = ((r*tokensPerRank+m)*19 + s*15) % numExperts
				weights[s] = afmoeBF16(2.826 / float32(topK))
			}
			rankTopIdx[r][m] = ids
			rankTopWeight[r][m] = weights
		}
	}

	var faultBF16, faultMXFP8 int32
	dispBF16, err := ExecuteEP4NVLinkDispatchBF16(rankTokens, rankTopIdx, rankTopWeight, hidden, topK, totalTokens*topK, &faultBF16)
	if err != nil {
		t.Fatalf("ExecuteEP4NVLinkDispatchBF16: %v", err)
	}
	dispMXFP8, err := ExecuteEP4NVLinkDispatchMXFP8(rankTokens, rankTopIdx, rankTopWeight, hidden, topK, totalTokens*topK, &faultMXFP8)
	if err != nil {
		t.Fatalf("ExecuteEP4NVLinkDispatchMXFP8: %v", err)
	}

	// Verify ~48.4% NVLink payload byte reduction:
	// BF16 = 2*H bytes/token; MXFP8 = H + H/32 = 1.03125*H bytes/token -> 48.4375% reduction.
	reduction := 1.0 - float64(dispMXFP8.WirePayloadBytes)/float64(dispBF16.WirePayloadBytes)
	if reduction < 0.48 || reduction > 0.49 {
		t.Fatalf("MXFP8 NVLink byte reduction = %.4f (MXFP8=%d, BF16=%d), want ~0.4844",
			reduction, dispMXFP8.WirePayloadBytes, dispBF16.WirePayloadBytes)
	}

	peerOutBF16, err := EvaluateEP4RankLocalExperts(dispBF16, rankExperts, &faultBF16)
	if err != nil {
		t.Fatalf("EvaluateEP4RankLocalExperts BF16: %v", err)
	}
	peerOutMXFP8, err := EvaluateEP4RankLocalExperts(dispMXFP8, rankExperts, &faultMXFP8)
	if err != nil {
		t.Fatalf("EvaluateEP4RankLocalExperts MXFP8: %v", err)
	}

	combBF16, err := ExecuteEP4NVLinkCombineBF16(peerOutBF16, rankTopIdx, rankTopWeight, dispBF16.DispatchDstSlots, rankSharedOut, rankResidual, 1.0, hidden, topK, true, &faultBF16)
	if err != nil {
		t.Fatalf("ExecuteEP4NVLinkCombineBF16 (BF16): %v", err)
	}
	combMXFP8, err := ExecuteEP4NVLinkCombineBF16(peerOutMXFP8, rankTopIdx, rankTopWeight, dispMXFP8.DispatchDstSlots, rankSharedOut, rankResidual, 1.0, hidden, topK, true, &faultMXFP8)
	if err != nil {
		t.Fatalf("ExecuteEP4NVLinkCombineBF16 (MXFP8): %v", err)
	}

	var dot, normA, normB float64
	for r := range afmoeEP4Degree {
		for m := range tokensPerRank {
			for c := range hidden {
				a := float64(combBF16[r][m][c])
				b := float64(combMXFP8[r][m][c])
				dot += a * b
				normA += a * a
				normB += b * b
			}
		}
	}
	cosSim := dot / (math.Sqrt(normA) * math.Sqrt(normB))
	if cosSim <= 0.999 {
		t.Fatalf("MXFP8 vs BF16 combine cosine similarity = %.6f, want > 0.999", cosSim)
	}
}

func TestAfmoeNVLSMultimemAllReduceAndFaultStop(t *testing.T) {
	const numElements = 64
	var peers [afmoeEP4Degree][]float32
	want := make([]float32, numElements)

	for r := range afmoeEP4Degree {
		peers[r] = make([]float32, numElements)
		for i := range numElements {
			val := afmoeBF16(float32(r+1)*0.25 + float32(i)*0.03125)
			peers[r][i] = val
		}
	}
	for i := range numElements {
		var sum float32
		for r := range afmoeEP4Degree {
			sum += afmoeBF16(peers[r][i])
		}
		want[i] = afmoeBF16(sum)
	}

	var fault int32
	got, err := ExecuteNVLSMultimemAllReduceBF16(&peers, &fault)
	if err != nil {
		t.Fatalf("ExecuteNVLSMultimemAllReduceBF16: %v", err)
	}
	if fault != 0 {
		t.Fatalf("unexpected fault=%d", fault)
	}
	if !slices.Equal(got, want) {
		t.Fatalf("NVLS all-reduce output mismatch:\ngot:  %v\nwant: %v", got[:8], want[:8])
	}
	for r := range afmoeEP4Degree {
		if !slices.Equal(peers[r], want) {
			t.Fatalf("rank %d multicast store buffer mismatch", r)
		}
	}

	// Verify fail-stop behavior when d_fault != 0 prior to launch.
	sentinel := float32(42.0)
	for r := range afmoeEP4Degree {
		peers[r][0] = sentinel
	}
	injectedFault := int32(1)
	if _, err := ExecuteNVLSMultimemAllReduceBF16(&peers, &injectedFault); err == nil {
		t.Fatal("expected ExecuteNVLSMultimemAllReduceBF16 to fail-stop when d_fault != 0")
	}
	if peers[0][0] != sentinel {
		t.Fatalf("fail-stop mutated peer buffer: got %v, want %v", peers[0][0], sentinel)
	}

	// Verify fail-stop across dispatch and combine entry points as well.
	var emptyTokens [afmoeEP4Degree][][]float32
	var emptyIdx [afmoeEP4Degree][][]int
	var emptyWeights [afmoeEP4Degree][][]float32
	var emptySlots [afmoeEP4Degree][]int
	if _, err := ExecuteEP4NVLinkDispatchBF16(emptyTokens, emptyIdx, emptyWeights, 64, 8, 32, &injectedFault); err == nil {
		t.Fatal("expected ExecuteEP4NVLinkDispatchBF16 to fail-stop when d_fault != 0")
	}
	if _, err := ExecuteEP4NVLinkDispatchMXFP8(emptyTokens, emptyIdx, emptyWeights, 64, 8, 32, &injectedFault); err == nil {
		t.Fatal("expected ExecuteEP4NVLinkDispatchMXFP8 to fail-stop when d_fault != 0")
	}
	if _, err := ExecuteEP4NVLinkCombineBF16(emptyTokens, emptyIdx, emptyWeights, emptySlots, emptyTokens, emptyTokens, 1.0, 64, 8, false, &injectedFault); err == nil {
		t.Fatal("expected ExecuteEP4NVLinkCombineBF16 to fail-stop when d_fault != 0")
	}
}
