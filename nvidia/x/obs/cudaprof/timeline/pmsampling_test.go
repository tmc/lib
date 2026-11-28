package timeline_test

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestDecodePMSamplingTimelineAlignment(t *testing.T) {
	b := obsjournaltest.NewWithCapability(map[string]any{
		"kind":                    "capability",
		"activity":                true,
		"clocks_unified":          true,
		"pm_sampling":             "requested",
		"pm_sampling_interval_us": 1000,
	})
	// Device activity window: [1000, 3000].
	b.Named("kernel", "gemm_bf16", 1000, 2000, 1)
	b.Named("kernel", "allreduce_nvlink", 2000, 3000, 2)
	// One sample before window (excluded from aligned window), two overlapping, one after.
	b.Append(wire.KindPMSample, map[string]any{
		"kind": "pmsample", "device": 0, "start": 100, "end": 500,
		"metrics": map[string]float64{
			"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":             5.0,
			"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": 0.0,
			"nvlrx__bytes.sum.per_second":                                     0.0,
			"nvltx__bytes.sum.per_second":                                     0.0,
		},
	})
	b.Append(wire.KindPMSample, map[string]any{
		"kind": "pmsample", "device": 0, "start": 1000, "end": 2000, "collection_window_required": true,
		"metrics": map[string]float64{
			"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":             80.0,
			"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": 60.0,
			"nvlrx__bytes.sum.per_second":                                     10e9,
			"nvltx__bytes.sum.per_second":                                     20e9,
		},
	})
	b.Append(wire.KindPMSample, map[string]any{
		"kind": "pmsample", "device": 0, "start": 2000, "end": 3000,
		"metrics": map[string]float64{
			"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":             40.0,
			"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": 20.0,
			"nvlrx__bytes.sum.per_second":                                     30e9,
			"nvltx__bytes.sum.per_second":                                     40e9,
		},
	})
	b.Append(wire.KindPMSample, map[string]any{
		"kind": "pmsample", "device": 0, "start": 5000, "end": 6000,
		"metrics": map[string]float64{
			"sm__cycles_active.avg.pct_of_peak_sustained_elapsed": 1.0,
		},
	})
	b.Append(wire.KindPMSample, map[string]any{
		"kind": "pmsample_window", "device": 0, "start": 1000, "end": 3000,
	})
	b.Append(wire.KindPMSample, map[string]any{
		"kind":             "pmsampling",
		"requested":        true,
		"active":           true,
		"interval_us":      1000,
		"samples":          4,
		"written":          4,
		"dropped":          0,
		"overflows":        0,
		"decode_calls":     2,
		"decode_nanos":     350000,
		"collection_nanos": 6000000,
		"metrics":          timeline.DefaultPMMetrics,
		"error":            "",
	})

	cap := obsjournaltest.Capture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())
	journals, err := timeline.Journals(cap)
	if err != nil {
		t.Fatalf("timeline.Journals: %v", err)
	}
	rec, err := timeline.Decode(journals, timeline.MaxRecords, 16<<20)
	if err != nil {
		t.Fatalf("timeline.Decode: %v", err)
	}
	if len(rec.PMSamples) != 4 {
		t.Fatalf("len(PMSamples) = %d, want 4", len(rec.PMSamples))
	}
	sum := rec.PMSamplingSummary()
	if sum == nil {
		t.Fatal("PMSamplingSummary = nil, want non-nil")
	}
	if !rec.PMSamples[1].CollectionWindowRequired || len(rec.PMWindows) != 1 || sum.AlignmentBasis != "pm_collection" || sum.Samples != 4 || sum.AlignedSamples != 2 {
		t.Fatalf("Samples/AlignedSamples = %d/%d, want 4/2", sum.Samples, sum.AlignedSamples)
	}
	if sum.WindowStart != 1000 || sum.WindowEnd != 3000 {
		t.Fatalf("Window = [%d,%d], want [1000,3000]", sum.WindowStart, sum.WindowEnd)
	}
	if sum.SMActivePct == nil || math.Abs(sum.SMActivePct.Mean-60.0) > 1e-6 {
		t.Fatalf("SMActivePct = %+v, want mean 60.0", sum.SMActivePct)
	}
	if sum.TensorPipePct == nil || math.Abs(sum.TensorPipePct.Mean-40.0) > 1e-6 {
		t.Fatalf("TensorPipePct = %+v, want mean 40.0", sum.TensorPipePct)
	}
	if sum.NVLinkThroughputGBps == nil || math.Abs(*sum.NVLinkThroughputGBps-50.0) > 1e-6 {
		t.Fatalf("NVLinkThroughputGBps = %v, want 50.0 (RX mean 20 GB/s + TX mean 30 GB/s)", sum.NVLinkThroughputGBps)
	}
	if sum.Overhead == nil || !sum.Overhead.Active || sum.Overhead.DecodeNanos != 350000 || sum.Overhead.CollectionNanos != 6000000 {
		t.Fatalf("Overhead = %+v, want active with decode/collection nanos", sum.Overhead)
	}
}

func TestMergePMSamplingOverhead(t *testing.T) {
	a := &timeline.PMSamplingOverhead{
		Requested:       true,
		Active:          true,
		IntervalUS:      500,
		Samples:         10,
		Written:         9,
		Dropped:         1,
		Overflows:       0,
		DecodeCalls:     2,
		DecodeNanos:     1000,
		CollectionNanos: 5000,
		Metrics:         []string{"sm__cycles_active.avg.pct_of_peak_sustained_elapsed"},
	}
	b := &timeline.PMSamplingOverhead{
		Requested:       true,
		Active:          true,
		IntervalUS:      500,
		Samples:         15,
		Written:         15,
		Dropped:         0,
		Overflows:       1,
		DecodeCalls:     3,
		DecodeNanos:     2500,
		CollectionNanos: 8000,
	}
	merged := timeline.MergePMSamplingOverhead(a, b)
	if merged.Samples != 25 || merged.Written != 24 || merged.Dropped != 1 || merged.Overflows != 1 {
		t.Fatalf("merged counts = %+v", merged)
	}
	if merged.DecodeCalls != 5 || merged.DecodeNanos != 3500 || merged.CollectionNanos != 8000 {
		t.Fatalf("merged timings = %+v", merged)
	}
}

func TestPMSamplingSummaryIncludesGraphEnvelope(t *testing.T) {
	r := timeline.Records{
		Activities: []timeline.Activity{{Subtype: "kernel", Start: 10, End: 20}},
		Graphs:     []timeline.Activity{{Subtype: "graph_trace", Start: 30, End: 40}},
		PMSamples:  []timeline.PMSample{{Start: 12, End: 13}, {Start: 35, End: 36}, {Start: 50, End: 51}},
	}
	s := r.PMSamplingSummary()
	if s.WindowStart != 10 || s.WindowEnd != 40 || s.AlignedSamples != 2 || s.Samples != 3 {
		t.Fatalf("PM summary = %+v, want 2 of 3 overlapping [10,40]", s)
	}
}

func TestPMCollectionWindowsAlignSeparateIntervals(t *testing.T) {
	for _, subtype := range []string{"graph_trace", "kernel"} {
		t.Run(subtype, func(t *testing.T) {
			records := timeline.Records{
				PMWindows: []timeline.PMWindow{
					{Journal: "producer", Device: 0, Start: 100, End: 200},
					{Journal: "producer", Device: 0, Start: 300, End: 400},
					{Journal: "foreign", Device: 0, Start: 200, End: 300},
					{Journal: "producer", Device: 1, Start: 200, End: 300},
				},
			}
			if subtype == "graph_trace" {
				records.Graphs = []timeline.Activity{{Journal: "producer", Subtype: subtype, Start: 125, End: 175}}
			} else {
				records.Activities = []timeline.Activity{{Journal: "producer", Subtype: subtype, Start: 125, End: 175}}
			}
			for i := range 99 {
				start := int64(99 + i)
				if i >= 50 {
					start = 351 + int64(i-50)
				}
				records.PMSamples = append(records.PMSamples, timeline.PMSample{
					Journal: "producer", Start: start, End: start + 2, Metrics: map[string]float64{"metric": 1},
				})
			}
			records.PMSamples = append(records.PMSamples, timeline.PMSample{
				Journal: "producer", Start: 200, End: 300, Metrics: map[string]float64{"metric": 99},
			})
			s := records.PMSamplingSummary()
			if s.Samples != 100 || s.AlignedSamples != 99 || s.AlignmentBasis != "pm_collection" ||
				(s.DeviceOverlapSamples == nil || *s.DeviceOverlapSamples != 25) || len(s.Metrics) != 1 || s.Metrics[0].Mean != 1 {
				t.Fatalf("PM alignment = %+v", s)
			}
		})
	}
}

func TestPMAlignmentNeedsSameJournalAndDevice(t *testing.T) {
	samples := []timeline.PMSample{{Journal: "target", Start: 100, End: 200}}
	device := []timeline.PMWindow{{Journal: "other", Start: 100, End: 200},
		{Journal: "target", Device: 1, Start: 100, End: 200}}
	for _, spans := range [][]timeline.PMWindow{nil, device} {
		s := timeline.SummarizePMSamplingWindows(samples, nil, spans, nil)
		if s.AlignedSamples != 0 || s.DeviceOverlapSamples != nil || s.AlignmentBasis == "pm_collection" {
			t.Fatalf("unproven alignment = %+v", s)
		}
	}
}

func TestPMCollectionRequiredBySample(t *testing.T) {
	samples := []timeline.PMSample{
		{Journal: "modern", Start: 10, End: 20, CollectionWindowRequired: true, Metrics: map[string]float64{"metric": 1}},
		{Journal: "modern", Device: 1, Start: 10, End: 20, CollectionWindowRequired: true, Metrics: map[string]float64{"metric": 99}},
		{Journal: "legacy", Start: 10, End: 20, Metrics: map[string]float64{"metric": 3}},
	}
	device := []timeline.PMWindow{
		{Journal: "modern", Device: 1, Start: 10, End: 20},
		{Journal: "legacy", Start: 10, End: 20},
	}
	collection := []timeline.PMWindow{{Journal: "modern", Start: 10, End: 20}}
	s := timeline.SummarizePMSamplingWindows(samples, collection, device, nil)
	if s.AlignmentBasis != "mixed" || s.AlignedSamples != 2 || len(s.Metrics) != 1 || s.Metrics[0].Mean != 2 ||
		s.DeviceOverlapSamples == nil || *s.DeviceOverlapSamples != 2 {
		t.Fatalf("mixed PM alignment = %+v", s)
	}
	s = timeline.SummarizePMSamplingWindows(samples[:2], nil, device, nil)
	if s.AlignmentBasis != "unavailable" || s.AlignedSamples != 0 || len(s.Metrics) != 0 ||
		s.DeviceOverlapSamples == nil || *s.DeviceOverlapSamples != 1 {
		t.Fatalf("missing modern alignment = %+v", s)
	}
	s = timeline.SummarizePMSamplingWindow(samples[:2], 10, 20, true, nil)
	if s.AlignmentBasis != "unavailable" || s.AlignedSamples != 0 || len(s.Metrics) != 0 {
		t.Fatalf("explicit device envelope qualified modern samples: %+v", s)
	}
	s = timeline.SummarizePMSamplingWindows(samples[2:], nil, nil, nil)
	if s.AlignmentBasis != "none" || s.AlignedSamples != 0 || len(s.Metrics) != 1 || s.Metrics[0].Mean != 3 {
		t.Fatalf("legacy raw PM summary = %+v", s)
	}
}
