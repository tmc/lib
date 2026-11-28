package advise_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestAnalyzeSurfacesPMSamplingSummary(t *testing.T) {
	b := obsjournaltest.NewWithCapability(map[string]any{
		"kind":           "capability",
		"activity":       true,
		"clocks_unified": true,
		"pm_sampling":    "requested",
	})
	b.Named("kernel", "cutlass_gemm", 10_000, 20_000, 1)
	b.Append(wire.KindPMSample, map[string]any{
		"kind": "pmsample", "device": 0, "start": 10_000, "end": 15_000,
		"metrics": map[string]float64{
			"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":             75.0,
			"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": 55.0,
			"nvlrx__bytes.sum.per_second":                                     12e9,
			"nvltx__bytes.sum.per_second":                                     8e9,
		},
	})
	b.Append(wire.KindPMSample, map[string]any{
		"kind":             "pmsampling",
		"requested":        true,
		"active":           true,
		"interval_us":      1000,
		"samples":          1,
		"written":          1,
		"dropped":          0,
		"decode_calls":     1,
		"decode_nanos":     200_000,
		"collection_nanos": 10_000_000,
		"metrics":          timeline.DefaultPMMetrics,
	})

	cap := obsjournaltest.Capture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())
	report, err := advise.Analyze(cap)
	if err != nil {
		t.Fatalf("advise.Analyze: %v", err)
	}
	var found *advise.Item
	for i := range report.Items {
		if report.Items[i].Rule == "pm-sampling-summary" {
			found = &report.Items[i]
			break
		}
	}
	if found == nil {
		t.Fatalf("expected pm-sampling-summary item in report, got %d items", len(report.Items))
	}
	for _, want := range []string{"SM active mean 75.0%", "tensor pipe active mean 55.0%", "NVLink throughput mean 20.00 GB/s"} {
		if !strings.Contains(found.Finding, want) {
			t.Errorf("finding %q missing %q", found.Finding, want)
		}
	}
}

func TestAnalyzePMSamplingSinglePassHint(t *testing.T) {
	b := obsjournaltest.NewWithCapability(map[string]any{
		"kind":           "capability",
		"activity":       true,
		"clocks_unified": true,
		"pm_sampling":    "requested",
	})
	b.Named("kernel", "cutlass_gemm", 10_000, 20_000, 1)
	b.Append(wire.KindPMSample, map[string]any{
		"kind":        "pmsampling",
		"requested":   true,
		"active":      false,
		"interval_us": 100,
		"samples":     0,
		"written":     0,
		"error":       "PM sampling metrics require single pass",
	})

	cap := obsjournaltest.Capture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())
	report, err := advise.Analyze(cap)
	if err != nil {
		t.Fatalf("advise.Analyze: %v", err)
	}
	var found *advise.Item
	for i := range report.Items {
		if report.Items[i].Rule == "pm-sampling-single-pass" {
			found = &report.Items[i]
			break
		}
	}
	if found == nil {
		t.Fatalf("expected pm-sampling-single-pass item in report, got %d items", len(report.Items))
	}
	if !strings.Contains(found.ActionableRecommendation, "lts__t_sector_hit_rate.pct") || !strings.Contains(found.ActionableRecommendation, "sm_103") {
		t.Errorf("recommendation %q missing sm_103 lts__t_sector_hit_rate.pct guidance", found.ActionableRecommendation)
	}
}

func TestAnalyzePMSamplingTensorPipeStarved(t *testing.T) {
	b := obsjournaltest.NewWithCapability(map[string]any{
		"kind":           "capability",
		"activity":       true,
		"clocks_unified": true,
		"pm_sampling":    "requested",
	})
	b.Named("kernel", "tile_gemm", 10_000, 100_000_000, 1)
	b.Append(wire.KindPMSample, map[string]any{
		"kind": "pmsample", "device": 0, "start": 10_000, "end": 50_000_000,
		"metrics": map[string]float64{
			"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":             81.5,
			"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": 1.2,
		},
	})
	b.Append(wire.KindPMSample, map[string]any{
		"kind":             "pmsampling",
		"requested":        true,
		"active":           true,
		"interval_us":      1000,
		"samples":          1,
		"written":          1,
		"collection_nanos": 50_000_000,
		"metrics":          timeline.DefaultPMMetrics,
	})

	cap := obsjournaltest.Capture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())
	report, err := advise.Analyze(cap)
	if err != nil {
		t.Fatalf("advise.Analyze: %v", err)
	}
	var found *advise.Item
	for i := range report.Items {
		if report.Items[i].Rule == "tensor-pipe-starved" {
			found = &report.Items[i]
			break
		}
	}
	if found == nil {
		t.Fatalf("expected tensor-pipe-starved item in report, got items: %+v", report.Items)
	}
	if found.Severity != advise.SeverityReadFirst {
		t.Errorf("tensor-pipe-starved severity = %q, want %q", found.Severity, advise.SeverityReadFirst)
	}
	for _, want := range []string{"81.5%", "1.2%"} {
		if !strings.Contains(found.Finding, want) {
			t.Errorf("finding %q missing %q", found.Finding, want)
		}
	}
}

func TestAnalyzePMSamplingRecognizesL2Metrics(t *testing.T) {
	for _, tc := range []struct {
		name   string
		metric string
		val    float64
		want   string
	}{
		{
			name:   "lts_throughput",
			metric: "lts__throughput.avg.pct_of_peak_sustained_elapsed",
			val:    64.2,
			want:   "L2 throughput mean 64.2%",
		},
		{
			name:   "lts_t_sectors_pct",
			metric: "lts__t_sectors.avg.pct_of_peak_sustained_elapsed",
			val:    48.5,
			want:   "L2 sector throughput mean 48.5%",
		},
		{
			name:   "lts_t_sector_hit_rate",
			metric: "lts__t_sector_hit_rate.pct",
			val:    91.3,
			want:   "L2 hit rate mean 91.3%",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := obsjournaltest.NewWithCapability(map[string]any{
				"kind":           "capability",
				"activity":       true,
				"clocks_unified": true,
				"pm_sampling":    "requested",
			})
			b.Named("kernel", "k", 10_000, 20_000, 1)
			b.Append(wire.KindPMSample, map[string]any{
				"kind": "pmsample", "device": 0, "start": 10_000, "end": 15_000,
				"metrics": map[string]float64{
					"sm__cycles_active.avg.pct_of_peak_sustained_elapsed": 70.0,
					tc.metric: tc.val,
				},
			})
			b.Append(wire.KindPMSample, map[string]any{
				"kind":        "pmsampling",
				"requested":   true,
				"active":      true,
				"interval_us": 1000,
				"samples":     1,
				"written":     1,
				"metrics":     []string{"sm__cycles_active.avg.pct_of_peak_sustained_elapsed", tc.metric},
			})

			cap := obsjournaltest.Capture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())
			report, err := advise.Analyze(cap)
			if err != nil {
				t.Fatalf("advise.Analyze: %v", err)
			}
			var found *advise.Item
			for i := range report.Items {
				if report.Items[i].Rule == "pm-sampling-summary" {
					found = &report.Items[i]
					break
				}
			}
			if found == nil {
				t.Fatalf("expected pm-sampling-summary item in report")
			}
			if !strings.Contains(found.Finding, tc.want) {
				t.Errorf("finding %q missing %q", found.Finding, tc.want)
			}
		})
	}
}
