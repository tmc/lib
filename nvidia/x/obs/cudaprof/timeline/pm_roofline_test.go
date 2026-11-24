package timeline_test

import (
	"math"
	"regexp"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestAnalyzeGraphPMRooflineMultiReplayAndUndersampled(t *testing.T) {
	// 4 replays of GraphID 7 on device 0, each with 5 nodes:
	//   101: gemm_bf16       [base+0,     base+1000] -> tensor-bound (SM 85%, Tensor 65%, NVLink 0)
	//   102: allreduce_nvl   [base+1000,  base+2000] -> nvlink-bound (SM 25%, Tensor 0%, NVLink 120 GB/s)
	//   103: fused_rmsnorm   [base+2000,  base+3000] -> sm-active (SM 72%, Tensor 0%, NVLink 0)
	//   104: cold_gemv       [base+3000,  base+4000] -> memory-or-latency-bound (SM 28%, Tensor 10%, NVLink 0)
	//   105: tiny_barrier    [base+4050,  base+4060] -> undersampled (10ns, falls in gap between PM samples -> 0 hits)
	var rec timeline.Records
	for r := 0; r < 4; r++ {
		base := int64(10_000 + r*10_000)
		corr := uint32(100 + r)
		rec.Activities = append(rec.Activities,
			timeline.Activity{
				Journal: "j0", Subtype: "kernel", Name: "gemm_bf16",
				Device: 0, Stream: 7, Correlation: corr, GraphID: 7, GraphNodeID: 101,
				Start: base, End: base + 1000,
			},
			timeline.Activity{
				Journal: "j0", Subtype: "kernel", Name: "allreduce_nvl",
				Device: 0, Stream: 7, Correlation: corr, GraphID: 7, GraphNodeID: 102,
				Start: base + 1000, End: base + 2000,
			},
			timeline.Activity{
				Journal: "j0", Subtype: "kernel", Name: "fused_rmsnorm",
				Device: 0, Stream: 7, Correlation: corr, GraphID: 7, GraphNodeID: 103,
				Start: base + 2000, End: base + 3000,
			},
			timeline.Activity{
				Journal: "j0", Subtype: "kernel", Name: "cold_gemv",
				Device: 0, Stream: 7, Correlation: corr, GraphID: 7, GraphNodeID: 104,
				Start: base + 3000, End: base + 4000,
			},
			timeline.Activity{
				Journal: "j0", Subtype: "kernel", Name: "tiny_barrier",
				Device: 0, Stream: 7, Correlation: corr, GraphID: 7, GraphNodeID: 105,
				Start: base + 4050, End: base + 4060,
			},
		)

		// PM samples covering [base, base+4000] in 500ns windows; no sample touches [base+4050, base+4060].
		rec.PMSamples = append(rec.PMSamples,
			timeline.PMSample{
				Journal: "j0", Device: 0, Start: base, End: base + 500,
				Metrics: map[string]float64{
					"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":             80.0,
					"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": 60.0,
					"nvlrx__bytes.sum.per_second":                                     0,
					"nvltx__bytes.sum.per_second":                                     0,
				},
			},
			timeline.PMSample{
				Journal: "j0", Device: 0, Start: base + 500, End: base + 1000,
				Metrics: map[string]float64{
					"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":             90.0,
					"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": 70.0,
					"nvlrx__bytes.sum.per_second":                                     0,
					"nvltx__bytes.sum.per_second":                                     0,
				},
			},
			timeline.PMSample{
				Journal: "j0", Device: 0, Start: base + 1000, End: base + 2000,
				Metrics: map[string]float64{
					"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":             25.0,
					"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": 0.0,
					"nvlrx__bytes.sum.per_second":                                     50e9,
					"nvltx__bytes.sum.per_second":                                     70e9,
				},
			},
			timeline.PMSample{
				Journal: "j0", Device: 0, Start: base + 2000, End: base + 3000,
				Metrics: map[string]float64{
					"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":             72.0,
					"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": 0.0,
					"nvlrx__bytes.sum.per_second":                                     0,
					"nvltx__bytes.sum.per_second":                                     0,
				},
			},
			timeline.PMSample{
				Journal: "j0", Device: 0, Start: base + 3000, End: base + 4000,
				Metrics: map[string]float64{
					"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":             28.0,
					"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": 10.0,
					"nvlrx__bytes.sum.per_second":                                     0,
					"nvltx__bytes.sum.per_second":                                     0,
				},
			},
		)
	}

	// Add an unrelated device 1 sample overlapping device 0's tiny_barrier to verify device isolation.
	rec.PMSamples = append(rec.PMSamples, timeline.PMSample{
		Journal: "j0", Device: 1, Start: 14_000, End: 14_100,
		Metrics: map[string]float64{
			"sm__cycles_active.avg.pct_of_peak_sustained_elapsed": 99.0,
		},
	})

	bd := timeline.AnalyzeRecordsGraphs(rec, timeline.GraphAnalysisOptions{
		Roofline: true,
		Top:      0,
	})
	if bd.PMSamples != len(rec.PMSamples) {
		t.Fatalf("PMSamples = %d, want %d", bd.PMSamples, len(rec.PMSamples))
	}
	if len(bd.Graphs) != 1 {
		t.Fatalf("len(Graphs) = %d, want 1", len(bd.Graphs))
	}
	g := bd.Graphs[0]
	if len(g.NodeRoofline) != 5 {
		t.Fatalf("len(NodeRoofline) = %d, want 5", len(g.NodeRoofline))
	}

	byNode := make(map[uint64]timeline.NodeRoofline, len(g.NodeRoofline))
	for _, nr := range g.NodeRoofline {
		byNode[nr.GraphNodeID] = nr
	}

	// Node 101: gemm_bf16 -> tensor-bound, 8 hits (2 per replay x 4 replays), coverage 1.0, SM mean 85, Tensor mean 65.
	n101 := byNode[101]
	if n101.Bottleneck != timeline.RooflineTensorBound {
		t.Errorf("node 101 bottleneck = %q, want %q", n101.Bottleneck, timeline.RooflineTensorBound)
	}
	if n101.SampleHits != 8 || n101.MatchedReplays != 4 || math.Abs(n101.Coverage-1.0) > 1e-6 {
		t.Errorf("node 101 sampling = hits:%d replays:%d cov:%.3f", n101.SampleHits, n101.MatchedReplays, n101.Coverage)
	}
	if n101.SMActivePct == nil || math.Abs(n101.SMActivePct.Mean-85.0) > 1e-6 {
		t.Errorf("node 101 SM = %+v, want mean 85.0", n101.SMActivePct)
	}
	if n101.TensorPipePct == nil || math.Abs(n101.TensorPipePct.Mean-65.0) > 1e-6 {
		t.Errorf("node 101 Tensor = %+v, want mean 65.0", n101.TensorPipePct)
	}

	// Node 102: allreduce_nvl -> nvlink-bound, 120 GB/s (50 RX + 70 TX).
	n102 := byNode[102]
	if n102.Bottleneck != timeline.RooflineNVLinkBound {
		t.Errorf("node 102 bottleneck = %q, want %q", n102.Bottleneck, timeline.RooflineNVLinkBound)
	}
	if n102.NVLinkGBps == nil || math.Abs(n102.NVLinkGBps.Mean-120.0) > 1e-6 {
		t.Errorf("node 102 NVLink = %+v, want mean 120.0", n102.NVLinkGBps)
	}

	// Node 103: fused_rmsnorm -> sm-active.
	n103 := byNode[103]
	if n103.Bottleneck != timeline.RooflineSMActive {
		t.Errorf("node 103 bottleneck = %q, want %q", n103.Bottleneck, timeline.RooflineSMActive)
	}

	// Node 104: cold_gemv -> memory-or-latency-bound.
	n104 := byNode[104]
	if n104.Bottleneck != timeline.RooflineMemoryOrLatencyBound {
		t.Errorf("node 104 bottleneck = %q, want %q", n104.Bottleneck, timeline.RooflineMemoryOrLatencyBound)
	}

	// Node 105: tiny_barrier -> undersampled, 0 hits, nil metrics (never fabricated).
	n105 := byNode[105]
	if n105.Bottleneck != timeline.RooflineUndersampled || n105.SampleHits != 0 || n105.Confidence != timeline.RooflineConfidenceNone {
		t.Errorf("node 105 = %+v, want undersampled with 0 hits", n105)
	}
	if n105.SMActivePct != nil || n105.TensorPipePct != nil || n105.NVLinkGBps != nil {
		t.Errorf("node 105 fabricated metrics: SM=%v Tensor=%v NVLink=%v", n105.SMActivePct, n105.TensorPipePct, n105.NVLinkGBps)
	}
}

func TestAnalyzeGraphPMRooflineOverlapWeightingAndPointSamples(t *testing.T) {
	// Single activity [1000, 2000]:
	//   Sample 1: [500, 1200] -> overlap 200 / 700 (weight ~0.2857), SM = 10%
	//   Sample 2: [1200, 2000] -> overlap 800 / 800 (weight 1.0),    SM = 90%
	// Weighted mean = (10*(2/7) + 90*1) / (2/7 + 1) = (20/7 + 630/7) / (9/7) = 650/9 = 72.222...
	// Weighted p50 = 90.0 (since weight 1.0 > half of 9/7 = 4.5/7).
	replays := [][]timeline.Activity{{
		{
			Subtype: "kernel", Name: "weighted_kernel",
			Device: 0, GraphID: 1, GraphNodeID: 1,
			Start: 1000, End: 2000,
		},
	}}
	samples := []timeline.PMSample{
		{
			Device: 0, Start: 500, End: 1200,
			Metrics: map[string]float64{"sm__cycles_active.avg.pct_of_peak_sustained_elapsed": 10.0},
		},
		{
			Device: 0, Start: 1200, End: 2000,
			Metrics: map[string]float64{"sm__cycles_active.avg.pct_of_peak_sustained_elapsed": 90.0},
		},
	}
	nodes, _ := timeline.AnalyzeGraphPMRoofline(replays, samples, nil, nil, 0)
	if len(nodes) != 1 {
		t.Fatalf("len(nodes) = %d, want 1", len(nodes))
	}
	wantMean := 650.0 / 9.0
	if nodes[0].SMActivePct == nil || math.Abs(nodes[0].SMActivePct.Mean-wantMean) > 1e-6 || math.Abs(nodes[0].SMActivePct.P50-90.0) > 1e-6 {
		t.Fatalf("weighted SM = %+v, want mean=%.4f p50=90.0", nodes[0].SMActivePct, wantMean)
	}
	if math.Abs(nodes[0].Coverage-1.0) > 1e-6 {
		t.Errorf("coverage = %.3f, want 1.0", nodes[0].Coverage)
	}

	// Point-in-interval containment (End == Start).
	pointSamples := []timeline.PMSample{
		{
			Device: 0, Start: 1500, End: 1500,
			Metrics: map[string]float64{"sm__cycles_active.avg.pct_of_peak_sustained_elapsed": 60.0},
		},
		{
			Device: 0, Start: 2500, End: 2500, // outside [1000, 2000]
			Metrics: map[string]float64{"sm__cycles_active.avg.pct_of_peak_sustained_elapsed": 5.0},
		},
	}
	pNodes, _ := timeline.AnalyzeGraphPMRoofline(replays, pointSamples, nil, nil, 0)
	if len(pNodes) != 1 || pNodes[0].SampleHits != 1 || pNodes[0].SMActivePct == nil || math.Abs(pNodes[0].SMActivePct.Mean-60.0) > 1e-6 {
		t.Fatalf("point sample node = %+v, want 1 hit SM=60.0", pNodes)
	}
}

func TestAnalyzeGraphPMRooflineLooped3xPassDeltas(t *testing.T) {
	// Looped 3x graph: range 1:3:3 (prefix: 1 layer [0], loop: layers 1..2 x 3 passes, suffix: 1 layer [3]).
	// Total 8 visits per replay, 2 replays.
	// Pass 1 (cold HBM):   SM=35%, Tensor=20%, DRAM=80%, L2=20% -> memory-or-latency-bound
	// Pass 2 (warm L2):    SM=75%, Tensor=55%, DRAM=25%, L2=82% -> tensor-bound (SM +40pp, tensor +35pp, DRAM -55pp)
	// Pass 3 (warm L2):    SM=80%, Tensor=60%, DRAM=20%, L2=88% -> tensor-bound (SM +45pp, tensor +40pp, DRAM -60pp)
	var rec timeline.Records
	for r := 0; r < 2; r++ {
		ts := int64(100_000 + r*100_000)
		corr := uint32(10 + r)
		nodeID := uint64(1)
		for v := 0; v < 8; v++ {
			var sm, tensor, dram, l2 float64
			switch {
			case v < 1: // Prefix
				sm, tensor, dram, l2 = 55, 30, 50, 50
			case v < 3: // Pass 1
				sm, tensor, dram, l2 = 35, 20, 80, 20
			case v < 5: // Pass 2
				sm, tensor, dram, l2 = 75, 55, 25, 82
			case v < 7: // Pass 3
				sm, tensor, dram, l2 = 80, 60, 20, 88
			default: // Suffix
				sm, tensor, dram, l2 = 55, 30, 50, 50
			}
			for _, name := range []string{"fused_add_rmsnorm", "gemm_layer"} {
				start, end := ts, ts+1000
				rec.Activities = append(rec.Activities, timeline.Activity{
					Journal: "j0", Subtype: "kernel", Name: name,
					Device: 0, Stream: 7, Correlation: corr, GraphID: 42, GraphNodeID: nodeID,
					Start: start, End: end,
				})
				rec.PMSamples = append(rec.PMSamples, timeline.PMSample{
					Journal: "j0", Device: 0, Start: start, End: end,
					Metrics: map[string]float64{
						"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":             sm,
						"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": tensor,
						"dram__throughput.avg.pct_of_peak_sustained_elapsed":              dram,
						"lts__t_sector_hit_rate.pct":                                      l2,
					},
				})
				nodeID++
				ts = end
			}
		}
	}

	lr := timeline.LoopRange{Start: 1, End: 3, Passes: 3}
	bd := timeline.AnalyzeRecordsGraphs(rec, timeline.GraphAnalysisOptions{
		VisitAnchor: regexp.MustCompile(`^fused_add_rmsnorm$`),
		LoopRange:   &lr,
		Roofline:    true,
		Top:         0,
	})
	if len(bd.Graphs) != 1 {
		t.Fatalf("len(Graphs) = %d, want 1", len(bd.Graphs))
	}
	g := bd.Graphs[0]
	if g.PassRoofline == nil {
		t.Fatal("PassRoofline = nil")
	}
	if len(g.PassRoofline.Sections) != 5 {
		t.Fatalf("len(Sections) = %d, want 5", len(g.PassRoofline.Sections))
	}
	if g.PassRoofline.Sections[1].Name != "Pass 1" || g.PassRoofline.Sections[1].Bottleneck != timeline.RooflineMemoryOrLatencyBound {
		t.Errorf("Pass 1 = %+v, want memory-or-latency-bound", g.PassRoofline.Sections[1])
	}
	if g.PassRoofline.Sections[2].Name != "Pass 2" || g.PassRoofline.Sections[2].Bottleneck != timeline.RooflineTensorBound {
		t.Errorf("Pass 2 = %+v, want tensor-bound", g.PassRoofline.Sections[2])
	}
	if g.PassRoofline.Sections[3].Name != "Pass 3" || g.PassRoofline.Sections[3].Bottleneck != timeline.RooflineTensorBound {
		t.Errorf("Pass 3 = %+v, want tensor-bound", g.PassRoofline.Sections[3])
	}
	if len(g.PassRoofline.Deltas) != 2 {
		t.Fatalf("len(Deltas) = %d, want 2", len(g.PassRoofline.Deltas))
	}
	d2 := g.PassRoofline.Deltas[0]
	if d2.Label != "Pass 2 vs Pass 1" ||
		d2.SMActivePctDelta == nil || math.Abs(*d2.SMActivePctDelta-40.0) > 1e-6 ||
		d2.TensorPipePctDelta == nil || math.Abs(*d2.TensorPipePctDelta-35.0) > 1e-6 ||
		d2.DRAMActivePctDelta == nil || math.Abs(*d2.DRAMActivePctDelta-(-55.0)) > 1e-6 ||
		d2.L2HitPctDelta == nil || math.Abs(*d2.L2HitPctDelta-62.0) > 1e-6 {
		t.Fatalf("Pass 2 vs Pass 1 delta = %+v", d2)
	}
	d3 := g.PassRoofline.Deltas[1]
	if d3.Label != "Pass 3 vs Pass 1" ||
		d3.SMActivePctDelta == nil || math.Abs(*d3.SMActivePctDelta-45.0) > 1e-6 ||
		d3.TensorPipePctDelta == nil || math.Abs(*d3.TensorPipePctDelta-40.0) > 1e-6 ||
		d3.DRAMActivePctDelta == nil || math.Abs(*d3.DRAMActivePctDelta-(-60.0)) > 1e-6 {
		t.Fatalf("Pass 3 vs Pass 1 delta = %+v", d3)
	}

	// Verify nodes carry Section/Pass attribution.
	foundPass2Node := false
	for _, nr := range g.NodeRoofline {
		if nr.Section == "Pass 2" && nr.Pass == 2 && nr.Bottleneck == timeline.RooflineTensorBound {
			foundPass2Node = true
			break
		}
	}
	if !foundPass2Node {
		t.Errorf("expected NodeRoofline entry tagged Section=Pass 2, Pass=2, Bottleneck=tensor-bound")
	}
}

func TestAnalyzeGraphPMRooflineCrossJournalSameDevice(t *testing.T) {
	// Rank 0 journal ("worker-tp0.journal") executes graph kernels on device 0,
	// while rank 1 journal ("worker-tp1.journal") collected PM samples for device 0
	// (and unrelated samples for device 1). Cross-journal join must match by DeviceID
	// while still isolating device 1 samples from device 0 kernels.
	rec := timeline.Records{
		Activities: []timeline.Activity{
			{
				Journal: "worker-tp0.journal", Subtype: "kernel", Name: "gemm_bf16",
				Device: 0, Stream: 1, Correlation: 10, GraphID: 7, GraphNodeID: 101,
				Start: 10_000, End: 11_000,
			},
		},
		PMSamples: []timeline.PMSample{
			{
				Journal: "worker-tp1.journal", Device: 0, Start: 10_000, End: 11_000,
				Metrics: map[string]float64{
					"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":             82.0,
					"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": 64.0,
				},
			},
			{
				Journal: "worker-tp1.journal", Device: 1, Start: 10_000, End: 11_000,
				Metrics: map[string]float64{
					"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":             5.0,
					"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": 1.0,
				},
			},
		},
	}

	bd := timeline.AnalyzeRecordsGraphs(rec, timeline.GraphAnalysisOptions{
		Roofline: true,
	})
	if len(bd.Graphs) != 1 || len(bd.Graphs[0].NodeRoofline) != 1 {
		t.Fatalf("unexpected graphs/roofline: %+v", bd.Graphs)
	}
	nr := bd.Graphs[0].NodeRoofline[0]
	if nr.SampleHits != 1 {
		t.Fatalf("SampleHits = %d, want 1", nr.SampleHits)
	}
	if nr.SMActivePct == nil || math.Abs(nr.SMActivePct.Mean-82.0) > 1e-6 {
		t.Fatalf("SMActivePct = %+v, want mean 82.0", nr.SMActivePct)
	}
	if nr.TensorPipePct == nil || math.Abs(nr.TensorPipePct.Mean-64.0) > 1e-6 {
		t.Fatalf("TensorPipePct = %+v, want mean 64.0", nr.TensorPipePct)
	}
	if nr.Bottleneck != timeline.RooflineTensorBound {
		t.Fatalf("Bottleneck = %q, want %q", nr.Bottleneck, timeline.RooflineTensorBound)
	}

	// Also verify opts.PMSamples supplies cross-journal PM samples when per-rank
	// records themselves carry no PMSamples.
	rankOnly := timeline.Records{Activities: rec.Activities}
	bdOpt := timeline.AnalyzeRecordsGraphs(rankOnly, timeline.GraphAnalysisOptions{
		Roofline:  true,
		PMSamples: rec.PMSamples,
	})
	if bdOpt.PMSamples != len(rec.PMSamples) {
		t.Fatalf("opts.PMSamples count = %d, want %d", bdOpt.PMSamples, len(rec.PMSamples))
	}
	if len(bdOpt.Graphs) != 1 || len(bdOpt.Graphs[0].NodeRoofline) != 1 || bdOpt.Graphs[0].NodeRoofline[0].SampleHits != 1 {
		t.Fatalf("opts.PMSamples roofline join failed: %+v", bdOpt.Graphs)
	}
}
