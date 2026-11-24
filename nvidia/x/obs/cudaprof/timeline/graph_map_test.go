package timeline

import (
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
)

func TestBuildGraphOriginMapInWindowNestedNVTX(t *testing.T) {
	records := Records{
		Ranges: []Range{
			// Outer capture-time NVTX stack on (j0, pid=100, tid=1).
			{Journal: "j0", Process: 100, Thread: 1, Name: "decode_step", Start: 100_000, End: 500_000},
			{Journal: "j0", Process: 100, Thread: 1, Name: "layer_0", Start: 120_000, End: 480_000},
			{Journal: "j0", Process: 100, Thread: 1, Name: "attention", Start: 150_000, End: 250_000},
			{Journal: "j0", Process: 100, Thread: 1, Name: "mlp", Start: 260_000, End: 380_000},
			// Replay-time NVTX range.
			{Journal: "j0", Process: 100, Thread: 1, Name: "graph_replay_loop", Start: 1_000_000, End: 2_000_000},
		},
		Calls: []Call{
			// Stream capture window [110_000, 490_000] containing 2 kernel launches.
			{Journal: "j0", Process: 100, Thread: 1, Domain: "runtime", CallbackID: uint32(cupti.RuntimeCBIDCudaStreamBeginCaptureV10000), Correlation: 1, Start: 110_000, End: 112_000},
			// Launch 0 under decode_step > layer_0 > attention (both runtime and driver with same corr=2).
			{Journal: "j0", Process: 100, Thread: 1, Domain: "runtime", CallbackID: uint32(cupti.RuntimeCBIDCudaLaunchKernelV7000), Correlation: 2, Start: 160_000, End: 170_000},
			{Journal: "j0", Process: 100, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 2, Start: 162_000, End: 168_000},
			// Launch 1 under decode_step > layer_0 > mlp.
			{Journal: "j0", Process: 100, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 3, Start: 280_000, End: 290_000},
			{Journal: "j0", Process: 100, Thread: 1, Domain: "runtime", CallbackID: uint32(cupti.RuntimeCBIDCudaStreamEndCaptureV10000), Correlation: 4, Start: 485_000, End: 490_000},

			// Two replays of GraphID 7.
			{Journal: "j0", Process: 100, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 10, Start: 1_100_000, End: 1_105_000},
			{Journal: "j0", Process: 100, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 11, Start: 1_500_000, End: 1_505_000},
		},
		Activities: []Activity{
			// Replay 1 (corr 10)
			{Journal: "j0", Subtype: "kernel", Name: "flash_attn_decode", Start: 1_110_000, End: 1_170_000, Correlation: 10, GraphID: 7, GraphNodeID: 101},
			{Journal: "j0", Subtype: "kernel", Name: "swiglu_mlp", Start: 1_170_000, End: 1_210_000, Correlation: 10, GraphID: 7, GraphNodeID: 102},
			// Replay 2 (corr 11)
			{Journal: "j0", Subtype: "kernel", Name: "flash_attn_decode", Start: 1_510_000, End: 1_590_000, Correlation: 11, GraphID: 7, GraphNodeID: 101},
			{Journal: "j0", Subtype: "kernel", Name: "swiglu_mlp", Start: 1_590_000, End: 1_650_000, Correlation: 11, GraphID: 7, GraphNodeID: 102},
		},
	}

	om := BuildGraphOriginMapFromRecords(records)
	if len(om.CaptureWindows) != 1 {
		t.Fatalf("len(CaptureWindows) = %d, want 1", len(om.CaptureWindows))
	}
	if len(om.CaptureWindows[0].CapturedNodes) != 2 {
		t.Fatalf("len(CapturedNodes) = %d, want 2 (runtime/driver dup should collapse)", len(om.CaptureWindows[0].CapturedNodes))
	}
	origin, ok := om.Origin("j0", 7)
	if !ok {
		t.Fatal("Origin(j0, 7) not found")
	}
	if origin.AttributionStatus != GraphAttributionCapturedInWindow {
		t.Errorf("AttributionStatus = %q, want %q", origin.AttributionStatus, GraphAttributionCapturedInWindow)
	}
	if origin.ReplayNVTXPath != "graph_replay_loop" {
		t.Errorf("ReplayNVTXPath = %q, want %q", origin.ReplayNVTXPath, "graph_replay_loop")
	}

	// Analyze only the steady-state replay window [1_000_000, 2_000_000]:
	// capture-time origin map from earlier in the journal must still attribute the replays!
	got := AnalyzeRecordsGraphs(records, GraphAnalysisOptions{
		Keep:        func(start, end int64) bool { return start >= 1_000_000 && end <= 2_000_000 },
		WindowNanos: 1_000_000,
		Top:         10,
	})
	if got.TotalGraphs != 1 || got.CapturedInWindowCount != 1 || got.ReplayOnlyCount != 0 {
		t.Fatalf("summary = (graphs=%d captured=%d replayOnly=%d), want (1, 1, 0)", got.TotalGraphs, got.CapturedInWindowCount, got.ReplayOnlyCount)
	}
	gs := got.Graphs[0]
	if gs.GraphID != 7 || gs.ReplayCount != 2 || gs.TotalGPUNanos != 240_000 || gs.MeanReplayNanos != 120_000 {
		t.Fatalf("GraphStat = %+v, want id=7 replays=2 total=240000 mean=120000", gs)
	}
	if gs.InteriorKernelCount != 4 || gs.CapturedInWindowCount != 4 || gs.ReplayOnlyCount != 0 || gs.UnattributedCount != 0 {
		t.Fatalf("kernel attribution counts = (interior=%d captured=%d replay=%d unattr=%d), want (4, 4, 0, 0)",
			gs.InteriorKernelCount, gs.CapturedInWindowCount, gs.ReplayOnlyCount, gs.UnattributedCount)
	}
	if len(gs.TopKernels) != 2 {
		t.Fatalf("len(TopKernels) = %d, want 2", len(gs.TopKernels))
	}
	if gs.TopKernels[0].Kernel != "flash_attn_decode" || gs.TopKernels[0].NVTXPath != "decode_step > layer_0 > attention" || gs.TopKernels[0].Source != KernelAttributionCaptureTime || gs.TopKernels[0].TotalNanos != 140_000 {
		t.Errorf("TopKernels[0] = %+v", gs.TopKernels[0])
	}
	if gs.TopKernels[1].Kernel != "swiglu_mlp" || gs.TopKernels[1].NVTXPath != "decode_step > layer_0 > mlp" || gs.TopKernels[1].Source != KernelAttributionCaptureTime || gs.TopKernels[1].TotalNanos != 100_000 {
		t.Errorf("TopKernels[1] = %+v", gs.TopKernels[1])
	}
	if len(gs.TopNVTXGroups) != 2 || gs.TopNVTXGroups[0].NVTXPath != "decode_step > layer_0 > attention" {
		t.Errorf("TopNVTXGroups = %+v", gs.TopNVTXGroups)
	}
}

func TestBuildGraphOriginMapPreCapturedFallback(t *testing.T) {
	// GraphID 42 was captured before the profiling window: no StreamBeginCapture
	// in the journal, only cuGraphLaunch replays enclosed by replay-time NVTX.
	// GraphID 99 was also pre-captured and has no NVTX ranges at all.
	records := Records{
		Ranges: []Range{
			{Journal: "j0", Process: 200, Thread: 2, Name: "serve_decode", Start: 2_000_000, End: 2_500_000},
			{Journal: "j0", Process: 200, Thread: 2, Name: "cuda_graph_bs16", Start: 2_050_000, End: 2_200_000},
		},
		Calls: []Call{
			{Journal: "j0", Process: 200, Thread: 2, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 50, Start: 2_100_000, End: 2_105_000},
			{Journal: "j0", Process: 200, Thread: 2, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 51, Start: 3_100_000, End: 3_105_000},
		},
		Activities: []Activity{
			{Journal: "j0", Subtype: "kernel", Name: "gemv_qkv", Start: 2_110_000, End: 2_160_000, Correlation: 50, GraphID: 42, GraphNodeID: 501},
			{Journal: "j0", Subtype: "kernel", Name: "rmsnorm", Start: 2_160_000, End: 2_180_000, Correlation: 50, GraphID: 42, GraphNodeID: 502},
			{Journal: "j0", Subtype: "kernel", Name: "untracked_kernel", Start: 3_110_000, End: 3_140_000, Correlation: 51, GraphID: 99, GraphNodeID: 601},
		},
	}

	got := AnalyzeRecordsGraphs(records, GraphAnalysisOptions{Top: 15})
	if got.TotalGraphs != 2 || got.CapturedInWindowCount != 0 || got.ReplayOnlyCount != 2 {
		t.Fatalf("summary = (graphs=%d captured=%d replayOnly=%d), want (2, 0, 2)", got.TotalGraphs, got.CapturedInWindowCount, got.ReplayOnlyCount)
	}

	// Graph 42 has 70_000 ns total, so it sorts first.
	g42 := got.Graphs[0]
	if g42.GraphID != 42 || g42.AttributionStatus != GraphAttributionCaptureOutsideWindow {
		t.Fatalf("g42 = %+v", g42)
	}
	if g42.ReplayNVTXPath != "serve_decode > cuda_graph_bs16" {
		t.Errorf("g42.ReplayNVTXPath = %q, want %q", g42.ReplayNVTXPath, "serve_decode > cuda_graph_bs16")
	}
	if g42.ReplayOnlyCount != 2 || g42.CapturedInWindowCount != 0 || g42.UnattributedCount != 0 {
		t.Errorf("g42 counts = (captured=%d replay=%d unattr=%d), want (0, 2, 0)", g42.CapturedInWindowCount, g42.ReplayOnlyCount, g42.UnattributedCount)
	}
	if len(g42.TopKernels) != 2 || g42.TopKernels[0].NVTXPath != "serve_decode > cuda_graph_bs16" || g42.TopKernels[0].Source != KernelAttributionReplayOnly {
		t.Errorf("g42.TopKernels = %+v", g42.TopKernels)
	}

	// Graph 99 has no NVTX context at all -> unattributed.
	g99 := got.Graphs[1]
	if g99.GraphID != 99 || g99.AttributionStatus != GraphAttributionCaptureOutsideWindow {
		t.Fatalf("g99 = %+v", g99)
	}
	if g99.UnattributedCount != 1 || g99.TopKernels[0].Source != KernelAttributionUnattributed || g99.TopKernels[0].NVTXPath != "" {
		t.Errorf("g99 = %+v", g99)
	}
	if len(g99.TopNVTXGroups) != 1 || g99.TopNVTXGroups[0].NVTXPath != "<unattributed>" {
		t.Errorf("g99.TopNVTXGroups = %+v", g99.TopNVTXGroups)
	}
}

func TestBuildGraphOriginMapLifecycleNodeID(t *testing.T) {
	ok := true
	records := Records{
		Ranges: []Range{
			{Journal: "j0", Process: 10, Thread: 1, Name: "explicit_graph", Start: 10_000, End: 90_000},
			{Journal: "j0", Process: 10, Thread: 1, Name: "node_b_op", Start: 20_000, End: 40_000},
			{Journal: "j0", Process: 10, Thread: 1, Name: "node_a_op", Start: 50_000, End: 70_000},
		},
		GraphLifecycle: []GraphEvent{
			{Journal: "j0", Process: 10, Thread: 1, Kind: "update_graph", NodeID: 9002, Start: 25_000, End: 30_000, Success: &ok},
			{Journal: "j0", Process: 10, Thread: 1, Kind: "update_graph", NodeID: 9001, Start: 55_000, End: 60_000, Success: &ok},
		},
		Calls: []Call{
			{Journal: "j0", Process: 10, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 77, Start: 200_000, End: 205_000},
		},
		Activities: []Activity{
			// Executed in reverse creation order (9001 before 9002): NodeID must still map accurately.
			{Journal: "j0", Subtype: "kernel", Name: "kernel_a", Start: 210_000, End: 240_000, Correlation: 77, GraphID: 3, GraphNodeID: 9001},
			{Journal: "j0", Subtype: "kernel", Name: "kernel_b", Start: 240_000, End: 260_000, Correlation: 77, GraphID: 3, GraphNodeID: 9002},
		},
	}

	got := AnalyzeRecordsGraphs(records, GraphAnalysisOptions{})
	if got.TotalGraphs != 1 || got.CapturedInWindowCount != 1 {
		t.Fatalf("got = %+v", got)
	}
	gs := got.Graphs[0]
	if gs.TopKernels[0].Kernel != "kernel_a" || gs.TopKernels[0].NVTXPath != "explicit_graph > node_a_op" {
		t.Errorf("TopKernels[0] = %+v", gs.TopKernels[0])
	}
	if gs.TopKernels[1].Kernel != "kernel_b" || gs.TopKernels[1].NVTXPath != "explicit_graph > node_b_op" {
		t.Errorf("TopKernels[1] = %+v", gs.TopKernels[1])
	}
}

func TestBuildGraphOriginMapZeroNodeIDAndEnvelopeOnly(t *testing.T) {
	// GraphID 5 has GraphNodeID==0 on replayed kernels (positional alignment).
	// GraphID 8 has only replay envelopes (no interior kernels).
	records := Records{
		Ranges: []Range{
			{Journal: "j0", Process: 10, Thread: 1, Name: "step", Start: 100, End: 500},
			{Journal: "j0", Process: 10, Thread: 1, Name: "op_a", Start: 120, End: 200},
			{Journal: "j0", Process: 10, Thread: 1, Name: "op_b", Start: 220, End: 300},
			{Journal: "j0", Process: 10, Thread: 1, Name: "envelope_replay", Start: 1000, End: 1500},
		},
		Calls: []Call{
			{Journal: "j0", Process: 10, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuStreamBeginCapture), Correlation: 1, Start: 110, End: 115},
			{Journal: "j0", Process: 10, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 2, Start: 150, End: 160},
			{Journal: "j0", Process: 10, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 3, Start: 250, End: 260},
			{Journal: "j0", Process: 10, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuStreamEndCapture), Correlation: 4, Start: 400, End: 410},
			{Journal: "j0", Process: 10, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 10, Start: 600, End: 610},
			{Journal: "j0", Process: 10, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 11, Start: 1100, End: 1110},
		},
		Activities: []Activity{
			{Journal: "j0", Subtype: "kernel", Name: "k0", Start: 620, End: 650, Correlation: 10, GraphID: 5, GraphNodeID: 0},
			{Journal: "j0", Subtype: "kernel", Name: "k1", Start: 650, End: 670, Correlation: 10, GraphID: 5, GraphNodeID: 0},
		},
		Graphs: []Activity{
			{Journal: "j0", Subtype: "graph_trace", Start: 1120, End: 1220, Correlation: 11, GraphID: 8},
		},
	}

	got := AnalyzeRecordsGraphs(records, GraphAnalysisOptions{})
	if got.TotalGraphs != 2 || got.CapturedInWindowCount != 1 || got.ReplayOnlyCount != 1 {
		t.Fatalf("summary = %+v, want 2 graphs (1 captured, 1 replay-only)", got)
	}
	// Graph 8 has 100ns envelope, Graph 5 has 50ns total -> Graph 8 sorts first.
	if got.Graphs[0].GraphID != 8 || got.Graphs[0].TotalGPUNanos != 100 || got.Graphs[0].ReplayNVTXPath != "envelope_replay" {
		t.Errorf("Graph 8 = %+v", got.Graphs[0])
	}
	g5 := got.Graphs[1]
	if g5.GraphID != 5 || g5.CapturedInWindowCount != 2 {
		t.Fatalf("Graph 5 = %+v", g5)
	}
	if g5.TopKernels[0].Kernel != "k0" || g5.TopKernels[0].NVTXPath != "step > op_a" {
		t.Errorf("g5.TopKernels[0] = %+v", g5.TopKernels[0])
	}
	if g5.TopKernels[1].Kernel != "k1" || g5.TopKernels[1].NVTXPath != "step > op_b" {
		t.Errorf("g5.TopKernels[1] = %+v", g5.TopKernels[1])
	}
}

func TestMergeCaptureOriginsCrossGeneration(t *testing.T) {
	// Capture A (startup/capture-only generation on journal "startup.journal"):
	//   - GraphID 7 captured in-window AND warmed up once (nodes 101=attention, 102=mlp).
	//   - Pure capture-only window (no replay in Capture A!) with 2 captured nodes (embed, norm).
	//   - Explicit GraphLifecycle node 9001 under "explicit > custom_op".
	ok := true
	startup := Records{
		Ranges: []Range{
			{Journal: "startup.journal", Process: 10, Thread: 1, Name: "model", Start: 100, End: 1000},
			{Journal: "startup.journal", Process: 10, Thread: 1, Name: "attn", Start: 150, End: 250},
			{Journal: "startup.journal", Process: 10, Thread: 1, Name: "mlp", Start: 260, End: 350},
			{Journal: "startup.journal", Process: 10, Thread: 1, Name: "pure_capture", Start: 500, End: 900},
			{Journal: "startup.journal", Process: 10, Thread: 1, Name: "embed", Start: 550, End: 650},
			{Journal: "startup.journal", Process: 10, Thread: 1, Name: "norm", Start: 700, End: 800},
			{Journal: "startup.journal", Process: 10, Thread: 1, Name: "explicit_op", Start: 910, End: 990},
		},
		Calls: []Call{
			// Window 1 -> GraphID 7 (with warmup replay).
			{Journal: "startup.journal", Process: 10, Thread: 1, Domain: "runtime", CallbackID: uint32(cupti.RuntimeCBIDCudaStreamBeginCaptureV10000), Correlation: 1, Start: 110, End: 115},
			{Journal: "startup.journal", Process: 10, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 2, Start: 180, End: 190},
			{Journal: "startup.journal", Process: 10, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 3, Start: 290, End: 300},
			{Journal: "startup.journal", Process: 10, Thread: 1, Domain: "runtime", CallbackID: uint32(cupti.RuntimeCBIDCudaStreamEndCaptureV10000), Correlation: 4, Start: 390, End: 400},
			// Warmup replay of GraphID 7.
			{Journal: "startup.journal", Process: 10, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 5, Start: 410, End: 415},

			// Window 2 -> Pure capture-only (NO replay in startup!).
			{Journal: "startup.journal", Process: 10, Thread: 1, Domain: "runtime", CallbackID: uint32(cupti.RuntimeCBIDCudaStreamBeginCaptureV10000), Correlation: 6, Start: 510, End: 515},
			{Journal: "startup.journal", Process: 10, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 7, Start: 580, End: 590},
			{Journal: "startup.journal", Process: 10, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 8, Start: 730, End: 740},
			{Journal: "startup.journal", Process: 10, Thread: 1, Domain: "runtime", CallbackID: uint32(cupti.RuntimeCBIDCudaStreamEndCaptureV10000), Correlation: 9, Start: 850, End: 860},
		},
		GraphLifecycle: []GraphEvent{
			{Journal: "startup.journal", Process: 10, Thread: 1, Kind: "update_graph", NodeID: 9001, Start: 930, End: 940, Success: &ok},
		},
		Activities: []Activity{
			{Journal: "startup.journal", Subtype: "kernel", Name: "flash_attn_decode", Start: 420, End: 450, Correlation: 5, GraphID: 7, GraphNodeID: 101},
			{Journal: "startup.journal", Subtype: "kernel", Name: "swiglu_mlp", Start: 450, End: 480, Correlation: 5, GraphID: 7, GraphNodeID: 102},
		},
	}
	captureOrigin := BuildGraphOriginMapFromRecords(startup)

	// Capture B (steady-state replay-only generation on a different journal "steady.journal"):
	//   - GraphID 7: matches by (GraphID, GraphNodeID) even when replayed in reverse node order.
	//   - GraphID 99: different GraphID, same kernel sequence [flash_attn_decode, swiglu_mlp] -> matches by kernel sequence!
	//   - GraphID 55: 2 kernels [tok_embed, rmsnorm] with no GraphID match -> matches unbound pure-capture window 2 by node count!
	//   - GraphID 88: 1 kernel with GraphNodeID 9001 -> matches by merged GraphLifecycle NodeID!
	steady := Records{
		Ranges: []Range{
			{Journal: "steady.journal", Process: 20, Thread: 1, Name: "steady_replay", Start: 1_000_000, End: 5_000_000},
		},
		Calls: []Call{
			{Journal: "steady.journal", Process: 20, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 10, Start: 1_100_000, End: 1_105_000},
			{Journal: "steady.journal", Process: 20, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 11, Start: 2_100_000, End: 2_105_000},
			{Journal: "steady.journal", Process: 20, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 12, Start: 3_100_000, End: 3_105_000},
			{Journal: "steady.journal", Process: 20, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 13, Start: 4_100_000, End: 4_105_000},
		},
		Activities: []Activity{
			// Graph 7: reverse node order, matched by (GraphID=7, GraphNodeID=102/101).
			{Journal: "steady.journal", Subtype: "kernel", Name: "swiglu_mlp", Start: 1_110_000, End: 1_150_000, Correlation: 10, GraphID: 7, GraphNodeID: 102},
			{Journal: "steady.journal", Subtype: "kernel", Name: "flash_attn_decode", Start: 1_150_000, End: 1_210_000, Correlation: 10, GraphID: 7, GraphNodeID: 101},
			// Graph 99: different GraphID, same kernel sequence.
			{Journal: "steady.journal", Subtype: "kernel", Name: "flash_attn_decode", Start: 2_110_000, End: 2_160_000, Correlation: 11, GraphID: 99, GraphNodeID: 0},
			{Journal: "steady.journal", Subtype: "kernel", Name: "swiglu_mlp", Start: 2_160_000, End: 2_190_000, Correlation: 11, GraphID: 99, GraphNodeID: 0},
			// Graph 55: matched to unbound pure capture window 2 (2 nodes).
			{Journal: "steady.journal", Subtype: "kernel", Name: "tok_embed", Start: 3_110_000, End: 3_140_000, Correlation: 12, GraphID: 55, GraphNodeID: 0},
			{Journal: "steady.journal", Subtype: "kernel", Name: "rmsnorm", Start: 3_140_000, End: 3_160_000, Correlation: 12, GraphID: 55, GraphNodeID: 0},
			// Graph 88: matched by GraphLifecycle NodeID 9001.
			{Journal: "steady.journal", Subtype: "kernel", Name: "custom_kernel", Start: 4_110_000, End: 4_130_000, Correlation: 13, GraphID: 88, GraphNodeID: 9001},
		},
	}

	got := AnalyzeRecordsGraphs(steady, GraphAnalysisOptions{
		CaptureOrigin: captureOrigin,
		Top:           10,
	})
	if got.TotalGraphs != 4 || got.CapturedInWindowCount != 4 || got.ReplayOnlyCount != 0 {
		t.Fatalf("summary = (total=%d captured=%d replayOnly=%d), want (4, 4, 0)", got.TotalGraphs, got.CapturedInWindowCount, got.ReplayOnlyCount)
	}

	byID := make(map[uint32]GraphStat, len(got.Graphs))
	for _, g := range got.Graphs {
		byID[g.GraphID] = g
	}

	// Graph 7: (GraphID, GraphNodeID) attribution.
	g7 := byID[7]
	if g7.CapturedInWindowCount != 2 || g7.TopKernels[0].Kernel != "flash_attn_decode" || g7.TopKernels[0].NVTXPath != "model > attn" ||
		g7.TopKernels[1].Kernel != "swiglu_mlp" || g7.TopKernels[1].NVTXPath != "model > mlp" {
		t.Errorf("Graph 7 = %+v", g7)
	}

	// Graph 99: kernel-sequence attribution.
	g99 := byID[99]
	if g99.CapturedInWindowCount != 2 || g99.TopKernels[0].NVTXPath != "model > attn" || g99.TopKernels[1].NVTXPath != "model > mlp" {
		t.Errorf("Graph 99 = %+v", g99)
	}

	// Graph 55: unbound capture-only window attribution.
	g55 := byID[55]
	if g55.CapturedInWindowCount != 2 || g55.TopKernels[0].NVTXPath != "model > pure_capture > embed" || g55.TopKernels[1].NVTXPath != "model > pure_capture > norm" {
		t.Errorf("Graph 55 = %+v", g55)
	}

	// Graph 88: GraphLifecycle NodeID attribution.
	g88 := byID[88]
	if g88.CapturedInWindowCount != 1 || g88.TopKernels[0].NVTXPath != "model > explicit_op" {
		t.Errorf("Graph 88 = %+v", g88)
	}
}

func TestBuildGraphOriginMapClonedLifecycleAndPreRangeCapture(t *testing.T) {
	// Simulates startup CUDA graph capture while cudaProfilerApi range is closed:
	// - No BeginCapture/EndCapture API calls were recorded before cudaProfilerStart.
	// - NVTX markers (model.layers.0, model.layers.0#2, model.layers.0#3) and
	//   GraphLifecycle resource callbacks (GRAPHNODE_CREATED with template node IDs
	//   4294967296..4294967298 and GRAPHNODE_CLONED with executable node IDs
	//   8589934592..8589934594 after capture_end) were retained.
	// - Lifecycle records carry Thread=0 (or a tid distinct from CUPTI marker's pthread id).
	// - After cudaProfilerStart, the graph replays under NVTX "trinity:decode_graph"
	//   carrying the cloned executable GraphNodeIDs 8589934592..8589934594.
	records := Records{
		Ranges: []Range{
			{Journal: "j0", Process: 100, Thread: 929793824, Name: "graph_capture_58", Start: 1000, End: 5000},
			{Journal: "j0", Process: 100, Thread: 929793824, Name: "model.layers.0", Start: 1100, End: 1900},
			{Journal: "j0", Process: 100, Thread: 929793824, Name: "model.layers.0#2", Start: 2100, End: 2900},
			{Journal: "j0", Process: 100, Thread: 929793824, Name: "model.layers.0#3", Start: 3100, End: 3900},
			{Journal: "j0", Process: 100, Thread: 929793824, Name: "trinity:decode_graph", Start: 10000, End: 20000},
		},
		GraphLifecycle: []GraphEvent{
			// Template node creations during capture (inside model.layers.0 / #2 / #3).
			{Journal: "j0", Domain: "resource", Kind: "resource", CallbackID: 12, NodeID: 4294967296, Start: 1500, End: 1500},
			{Journal: "j0", Domain: "resource", Kind: "resource", CallbackID: 12, NodeID: 4294967297, Start: 2500, End: 2500},
			{Journal: "j0", Domain: "resource", Kind: "resource", CallbackID: 12, NodeID: 4294967298, Start: 3500, End: 3500},
			// Executable node clones during cudaGraphInstantiate (after capture_end, outside layer NVTX ranges).
			{Journal: "j0", Domain: "resource", Kind: "resource", CallbackID: 20, NodeID: 8589934592, SourceNodeID: 4294967296, Start: 6000, End: 6000},
			{Journal: "j0", Domain: "resource", Kind: "resource", CallbackID: 20, NodeID: 8589934593, SourceNodeID: 4294967297, Start: 6100, End: 6100},
			{Journal: "j0", Domain: "resource", Kind: "resource", CallbackID: 20, NodeID: 8589934594, SourceNodeID: 4294967298, Start: 6200, End: 6200},
			// Subsequent resource lifecycle events on the executable nodes (SourceNodeID=0) inside outer range only:
			// clone inheritance must still win over outer-only post-capture events.
			{Journal: "j0", Domain: "resource", Kind: "resource", CallbackID: 14, NodeID: 8589934592, Start: 4500, End: 4500},
			{Journal: "j0", Domain: "resource", Kind: "resource", CallbackID: 14, NodeID: 8589934593, Start: 4600, End: 4600},
			{Journal: "j0", Domain: "resource", Kind: "resource", CallbackID: 14, NodeID: 8589934594, Start: 4700, End: 4700},
		},
		Calls: []Call{
			{Journal: "j0", Process: 100, Thread: 929793824, Domain: "runtime", CallbackID: uint32(cupti.RuntimeCBIDCudaGraphLaunchV10000), Correlation: 500, Start: 11000, End: 11050},
		},
		Activities: []Activity{
			{Journal: "j0", Subtype: "kernel", Name: "flash_fwd_kernel", Start: 12000, End: 13000, Correlation: 500, GraphID: 2, GraphNodeID: 8589934592},
			{Journal: "j0", Subtype: "kernel", Name: "flash_fwd_kernel", Start: 13000, End: 14000, Correlation: 500, GraphID: 2, GraphNodeID: 8589934593},
			{Journal: "j0", Subtype: "kernel", Name: "flash_fwd_kernel", Start: 14000, End: 15000, Correlation: 500, GraphID: 2, GraphNodeID: 8589934594},
		},
	}

	got := AnalyzeRecordsGraphs(records, GraphAnalysisOptions{})
	if got.TotalGraphs != 1 || got.CapturedInWindowCount != 1 || got.ReplayOnlyCount != 0 {
		t.Fatalf("summary = %+v, want 1 graph (1 captured-in-window, 0 replay-only)", got)
	}
	gs := got.Graphs[0]
	if gs.AttributionStatus != GraphAttributionCapturedInWindow {
		t.Fatalf("AttributionStatus = %q, want %q", gs.AttributionStatus, GraphAttributionCapturedInWindow)
	}
	if gs.CapturedInWindowCount != 3 || gs.ReplayOnlyCount != 0 {
		t.Fatalf("counts = captured %d replay-only %d, want 3 / 0", gs.CapturedInWindowCount, gs.ReplayOnlyCount)
	}
	paths := make(map[string]bool)
	for _, k := range gs.TopKernels {
		paths[k.NVTXPath] = true
		if k.Source != KernelAttributionCaptureTime {
			t.Errorf("kernel %+v source = %q, want %q", k, k.Source, KernelAttributionCaptureTime)
		}
	}
	for _, want := range []string{
		"graph_capture_58 > model.layers.0",
		"graph_capture_58 > model.layers.0#2",
		"graph_capture_58 > model.layers.0#3",
	} {
		if !paths[want] {
			t.Errorf("missing attributed capture-time path %q; got %v", want, paths)
		}
	}
}
