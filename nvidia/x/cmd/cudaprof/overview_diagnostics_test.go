package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestOverviewHTMLDiagnosticsSections(t *testing.T) {
	nvlinkGBps := 142.5
	fullDiag := &overviewDiagnostics{
		HostStraggler: &diagHostStraggler{
			Severity:       "Cost",
			EvidenceLevel:  "observed",
			Finding:        "Host-side straggler attribution across 4 late arrivals on 2/2 ranks.",
			Recommendation: "Remove cudaStreamSynchronize from step loop.",
			Summary: &advise.HostStragglerSummary{
				LateArrivals:  4,
				TotalLagNanos: 12_500_000,
				MinLagNanos:   50_000,
				ByRank: []advise.HostStragglerRankCount{
					{Name: "TP0", LateArrivals: 1, TotalLagNanos: 1_500_000},
					{Name: "TP1", LateArrivals: 3, TotalLagNanos: 11_000_000, RunqueueWaitNanos: 250_000},
				},
				Causes: []advise.HostStragglerCause{
					{
						Kind:               advise.HostStragglerSyncAPI,
						AttributedLagNanos: 11_000_000,
						SharePct:           88.0,
						ArrivalCount:       4,
						TopNames:           []string{"cudaStreamSynchronize"},
					},
				},
			},
		},
		LateStartComm: &diagLateStartComm{
			Severity:       "Cost",
			EvidenceLevel:  "observed",
			Finding:        "Rank TP1 consistently started its collective kernel last in 4 of 4 matched collectives.",
			Recommendation: "Inspect compute kernels preceding collectives on TP1.",
			Summary: &advise.LateStartCommSummary{
				MatchedCollectives:     4,
				SignificantCollectives: 4,
				MinDelayNanos:          10_000,
				Straggler:              "TP1",
				RankSkewStraggler:      "TP1",
				Agreement:              "agrees",
				Ranks: []advise.LateStartCommRank{
					{Name: "TP0", LateStartCount: 0, MeanStartDelayNanos: 0, P95StartDelayNanos: 0, MaxStartDelayNanos: 0, LastSharePct: 0},
					{Name: "TP1", LateStartCount: 4, MeanStartDelayNanos: 3_000_000, P95StartDelayNanos: 3_500_000, MaxStartDelayNanos: 4_000_000, LastSharePct: 100.0},
				},
			},
			ClockUncertainty: &advise.ClockUncertaintySummary{
				MaxUncertaintyUs: 2.5,
			},
		},
		PMSampling: &timeline.PMSamplingSummary{
			Samples:              100,
			AlignedSamples:       96,
			SMActivePct:          &timeline.PMMetricStat{Name: "sm__cycles_active.avg.pct_of_peak_sustained_elapsed", Samples: 96, Mean: 78.4, P50: 79.0, P95: 92.1, Max: 95.0},
			TensorPipePct:        &timeline.PMMetricStat{Name: "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed", Samples: 96, Mean: 54.2, P50: 55.0, P95: 71.0, Max: 74.5},
			NVLinkThroughputGBps: &nvlinkGBps,
			Metrics: []timeline.PMMetricStat{
				{Name: "sm__cycles_active.avg.pct_of_peak_sustained_elapsed", Samples: 96, Mean: 78.4, P50: 79.0, P95: 92.1, Max: 95.0},
			},
			Overhead: &timeline.PMSamplingOverhead{
				Requested:       true,
				Active:          true,
				IntervalUS:      1000,
				Samples:         100,
				Written:         100,
				DecodeNanos:     450_000,
				CollectionNanos: 120_000_000,
			},
		},
		Overhead: &advise.OverheadReport{
			Summary: advise.OverheadSummary{
				GraphTraceMode:   "node",
				RankCount:        2,
				TotalRecords:     4200,
				RecordsPerSec:    21_000,
				DroppedRecords:   0,
				DropRatePct:      0,
				FlushCount:       2,
				FlushTotalNanos:  1_200_000,
				FlushMaxNanos:    700_000,
				BufferFillMaxPct: 12.5,
				TaxLevel:         "low",
				Recommendations:  []string{"Profiler overhead is low."},
			},
			Ranks: []advise.OverheadRank{
				{
					Rank:           "TP0",
					GraphTraceMode: "node",
					TotalRecords:   2100,
					RecordsPerSec:  10_500,
					Flush:          advise.OverheadFlushStats{Count: 1, TotalNanos: 500_000, MaxNanos: 500_000, Source: "finalized"},
					Buffer:         advise.OverheadBufferStats{Buffers: 32, HighWater: 4, FillPct: 12.5},
					TaxLevel:       "low",
				},
				{
					Rank:           "TP1",
					GraphTraceMode: "node",
					TotalRecords:   2100,
					RecordsPerSec:  10_500,
					Flush:          advise.OverheadFlushStats{Count: 1, TotalNanos: 700_000, MaxNanos: 700_000, Source: "finalized"},
					Buffer:         advise.OverheadBufferStats{Buffers: 32, HighWater: 4, FillPct: 12.5},
					TaxLevel:       "low",
				},
			},
		},
	}

	records := timeline.Records{
		Activities: []timeline.Activity{
			{Journal: "j0", Device: 0, Stream: 1, Subtype: "kernel", Name: "gemm_f16", Start: 1_000, End: 2_000},
		},
	}
	report := cudaprof.AnalyzeOverview(records, "driver", nil)
	tl := buildOverviewTimeline(records, report, nil)

	tests := []struct {
		name      string
		diag      *overviewDiagnostics
		wantOpen  bool
		wantParts []string
		noParts   []string
	}{
		{
			name:     "all four populated",
			diag:     fullDiag,
			wantOpen: true,
			wantParts: []string{
				`id="overview-diagnostics" open`,
				"4/4 active",
				`id="diag-host-straggler"`,
				`id="diag-late-start-comm"`,
				`id="diag-pm-sampling"`,
				`id="diag-overhead"`,
				"sync-api",
				"cudaStreamSynchronize",
				"runq 250.0 us",
				"straggler: TP1 (agrees)",
				"Max clock uncertainty <strong>2.5 us</strong>",
				"96/100 aligned samples",
				"78.4%",
				"54.2%",
				"142.50 GB/s",
				"tax: low",
				"21.0k/s",
				"4/32 (12.5%)",
			},
		},
		{
			name:     "empty absent diagnostics",
			diag:     nil,
			wantOpen: false,
			wantParts: []string{
				`<details class="diag-panel" id="overview-diagnostics">`,
				"0/4 active",
				`id="diag-host-straggler"`,
				`id="diag-late-start-comm"`,
				`id="diag-pm-sampling"`,
				`id="diag-overhead"`,
				"None detected",
				"Not collected",
			},
			noParts: []string{
				`id="overview-diagnostics" open`,
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			res := overviewResult{
				Capture:      "test.pprof",
				Completeness: "passed",
				Overview:     report,
				Raw:          overviewRaw(records, report),
				Diagnostics:  tc.diag,
				timeline:     &tl,
			}
			var out1, out2 bytes.Buffer
			if err := writeOverviewHTML(&out1, res); err != nil {
				t.Fatalf("writeOverviewHTML: %v", err)
			}
			if err := writeOverviewHTML(&out2, res); err != nil {
				t.Fatalf("writeOverviewHTML second pass: %v", err)
			}
			if out1.String() != out2.String() {
				t.Fatal("HTML output with diagnostics is not deterministic")
			}
			html := out1.String()
			for _, want := range tc.wantParts {
				if !strings.Contains(html, want) {
					t.Errorf("HTML missing %q", want)
				}
			}
			for _, forbid := range tc.noParts {
				if strings.Contains(html, forbid) {
					t.Errorf("HTML unexpectedly contains %q", forbid)
				}
			}
			if count := strings.Count(html, "</script>"); count != 1 {
				t.Errorf("expected exactly 1 </script> tag, got %d", count)
			}
		})
	}
}

func TestOverviewHTMLDiagnosticsEscaping(t *testing.T) {
	xss := `<script>alert("diag")</script>`
	diag := &overviewDiagnostics{
		HostStraggler: &diagHostStraggler{
			Finding:        xss,
			Recommendation: xss,
			Summary: &advise.HostStragglerSummary{
				LateArrivals:  1,
				TotalLagNanos: 100_000,
				Causes: []advise.HostStragglerCause{
					{Kind: advise.HostStragglerNVTX, AttributedLagNanos: 100_000, SharePct: 100, ArrivalCount: 1, TopNames: []string{xss}},
				},
			},
		},
	}
	records := timeline.Records{}
	report := cudaprof.AnalyzeOverview(records, "driver", nil)
	res := overviewResult{
		Capture:      "xss.pprof",
		Completeness: "passed",
		Overview:     report,
		Diagnostics:  diag,
	}
	var buf bytes.Buffer
	if err := writeOverviewHTML(&buf, res); err != nil {
		t.Fatal(err)
	}
	html := buf.String()
	if strings.Contains(html, "<script>") {
		t.Fatal("unescaped <script> tag found in diagnostics HTML")
	}
	if !strings.Contains(html, "&lt;script&gt;alert(&#34;diag&#34;)&lt;/script&gt;") {
		t.Fatal("expected escaped finding text in diagnostics HTML")
	}
}

func TestOverviewCLISingleAndMultiProcessDiagnostics(t *testing.T) {
	dir := t.TempDir()

	t.Run("single-process with overhead and pm-sampling", func(t *testing.T) {
		b := newJournalBuilder()
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "gemm_f16", "device_id": 0, "stream_id": 7,
			"start": 1_000_000, "end": 2_000_000,
		})
		b.append(wire.KindPMSample, map[string]any{
			"kind": "pmsample", "device_id": 0,
			"start": 1_100_000, "end": 1_500_000,
			"metrics": map[string]float64{
				"sm__cycles_active.avg.pct_of_peak_sustained_elapsed": 81.5,
			},
		})
		b.append(wire.KindPMSample, map[string]any{
			"kind": "pmsampling", "requested": true, "active": true,
			"interval_us": 500, "samples": 1, "written": 1, "decode_nanos": 10000,
		})
		status := completeStatus()
		path := filepath.Join(dir, "single.pprof")
		htmlPath := filepath.Join(dir, "single.html")
		writeTestCaptureFile(t, path, testCapture(map[string][]byte{"capture.journal": b.finalize()}, status))

		var out bytes.Buffer
		if err := runOverview([]string{"-html", htmlPath, path}, &out); err != nil {
			t.Fatalf("runOverview single: %v", err)
		}
		var res overviewResult
		if err := json.Unmarshal(out.Bytes(), &res); err != nil {
			t.Fatalf("unmarshal overview JSON: %v", err)
		}
		if res.Diagnostics == nil || !res.Diagnostics.HasOverhead() || !res.Diagnostics.HasPMSampling() {
			t.Fatalf("expected overhead and pm-sampling diagnostics, got %+v", res.Diagnostics)
		}
		if res.Diagnostics.HasHostStraggler() || res.Diagnostics.HasLateStartComm() {
			t.Fatalf("single-process capture should not have multi-rank diagnostics: %+v", res.Diagnostics)
		}
		htmlBytes, err := os.ReadFile(htmlPath)
		if err != nil {
			t.Fatal(err)
		}
		html := string(htmlBytes)
		for _, want := range []string{"2/4 active", "81.5%", "tax: low", "None detected"} {
			if !strings.Contains(html, want) {
				t.Errorf("single-process HTML missing %q", want)
			}
		}
	})

	t.Run("multi-process with all four diagnostics", func(t *testing.T) {
		buildRankJournal := func(pid uint64, delayNS int64, withSync bool, withPM bool) []byte {
			b := newProcessJournalBuilder(pid, 1)
			const stepNS = int64(2_000_000)
			for i := int64(0); i < 3; i++ {
				base := int64(10_000_000) + i*stepNS
				if withSync {
					b.append(wire.KindAPI, map[string]any{
						"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuStreamSynchronize),
						"process_id": pid, "thread_id": 1,
						"start": base, "end": base + delayNS,
					})
				}
				b.append(wire.KindActivity, map[string]any{
					"kind": "activity", "subtype": "kernel", "valid": true,
					"name": "ncclDevKernel_AllReduce_Sum_f16", "device": 0, "context": 1, "stream": 7,
					"start": base + delayNS, "end": base + delayNS + 400_000,
				})
			}
			if withPM {
				b.append(wire.KindPMSample, map[string]any{
					"kind": "pmsample", "device_id": 0,
					"start": 10_100_000, "end": 10_300_000,
					"metrics": map[string]float64{
						"sm__cycles_active.avg.pct_of_peak_sustained_elapsed": 64.0,
					},
				})
				b.append(wire.KindPMSample, map[string]any{
					"kind": "pmsampling", "requested": true, "active": true,
					"interval_us": 1000, "samples": 1, "written": 1,
				})
			}
			return b.finalize()
		}

		status := completeStatus()
		status["capability"] = map[string]any{"clocks_unified": true}
		status["process_completeness"] = map[string]any{
			"schema": 1, "selection": "all", "complete": true, "finalized": 2, "empty": 1,
			"generations": []map[string]any{
				{"process": 100, "generation": 1, "role": "target", "command": "launcher", "state": "empty", "selected": true, "disposition": "finalized"},
				{"process": 101, "generation": 1, "role": "child", "command": "worker_TP0", "state": "finalized", "selected": true, "disposition": "finalized"},
				{"process": 102, "generation": 1, "role": "child", "command": "worker_TP1", "state": "finalized", "selected": true, "disposition": "finalized"},
			},
		}
		path := filepath.Join(dir, "multi.pprof")
		htmlPath := filepath.Join(dir, "multi.html")
		writeTestCaptureFile(t, path, testCapture(map[string][]byte{
			"capture.journal":                      newProcessJournalBuilder(100, 1).finalize(),
			"worker-process-101-1-capture.journal": buildRankJournal(101, 0, false, true),
			"worker-process-102-1-capture.journal": buildRankJournal(102, 200_000, true, false),
		}, status))

		var out bytes.Buffer
		if err := runOverview([]string{"-html", htmlPath, path}, &out); err != nil {
			t.Fatalf("runOverview multi: %v", err)
		}
		var res overviewResult
		if err := json.Unmarshal(out.Bytes(), &res); err != nil {
			t.Fatalf("unmarshal overview JSON: %v", err)
		}
		if res.Diagnostics == nil || res.Diagnostics.ActiveCount() != 4 {
			t.Fatalf("expected 4/4 active diagnostics, got %+v", res.Diagnostics)
		}
		htmlBytes, err := os.ReadFile(htmlPath)
		if err != nil {
			t.Fatal(err)
		}
		html := string(htmlBytes)
		for _, want := range []string{
			"4/4 active",
			"worker_TP1",
			"cuStreamSynchronize",
			"straggler: worker_TP1",
			"64.0%",
			"tax: low",
		} {
			if !strings.Contains(html, want) {
				t.Errorf("multi-process HTML missing %q", want)
			}
		}
	})
}
