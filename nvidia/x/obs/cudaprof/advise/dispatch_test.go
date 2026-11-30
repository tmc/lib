package advise

import (
	"encoding/json"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func TestAdvice_HostDispatchOverhead(t *testing.T) {
	cap := &obsprofcore.Capture{
		Files: map[string][]byte{"capture-status.json": apiRecordsFile(t, map[int]uint64{1: 100, 2: 100100})},
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
			Sample: []*profile.Sample{
				microKernelSample("gather", 1, 100, 200, 1),
				microKernelSample("gather", 1, 100100, 100200, 2),
			},
		},
	}
	report, err := Analyze(cap)
	if err != nil {
		t.Fatal(err)
	}
	for _, item := range report.Items {
		if item.Rule == "host-dispatch" {
			if item.EvidenceLevel != EvidenceObserved || item.Severity != SeverityCost {
				t.Fatalf("dispatch finding = %+v", item)
			}
			return
		}
	}
	t.Fatal("missing host dispatch overhead finding")
}

// dispatchSpanCapture renders one device timeline into both views advise reads
// it through: the journal the gaps analysis parses, and the profile samples
// plus host API records the dispatch-overhead audit correlates. A fixture that
// wrote only one of them would let the two disagree about the same capture,
// which is the condition the audit under test is supposed to resolve.
//
// The timeline matches concentratedIdleJournal: n kernels of kernelNs, with
// stallNs after the first and smallGapNs after the rest.
//
// submission places each launch call so that it is still open when the device
// goes idle, which is the driver submission arm -- the only idle batching
// recovers. Otherwise the call closes before its kernel starts, so the host was
// already ahead and the idle is something else.
func dispatchSpanCapture(t *testing.T, n int, kernelNs, smallGapNs, stallNs uint64, withJournal, submission bool) *obsprofcore.Capture {
	t.Helper()
	b := obsjournaltest.New()
	samples := make([]*profile.Sample, 0, n)
	apis := make([]map[string]any, 0, n)
	at := uint64(10_000)
	for i := 1; i <= n; i++ {
		start, end := at, at+kernelNs
		apiStart, apiEnd := start-400, start-100
		if submission && i > 1 {
			apiStart, apiEnd = start-smallGapNs-500, start-1_000
		}
		b.Kernel(start, end, uint32(i))
		b.API(apiStart, apiEnd, uint32(i))
		samples = append(samples, microKernelSample("gemm", 1, start, end, i))
		apis = append(apis, map[string]any{"domain": "driver", "correlation": i, "start": apiStart, "end": apiEnd})
		if i == 1 {
			at = end + stallNs
		} else {
			at = end + smallGapNs
		}
	}
	status, err := json.Marshal(map[string]any{"status": obsjournaltest.CompleteStatus(), "api_records": apis})
	if err != nil {
		t.Fatalf("marshal status: %v", err)
	}
	files := map[string][]byte{"capture-status.json": status}
	if withJournal {
		files["capture.journal"] = b.Finalize()
	}
	return &obsprofcore.Capture{
		Files: files,
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
			Sample:     samples,
		},
	}
}

// TestAdvice_DispatchOverheadIsNotASingleStall holds the host dispatch overhead
// finding to the gap distribution.
//
// The finding computes span - deviceTime and calls the difference dispatch
// overhead, then recommends batching or a CUDA graph. That subtraction cannot
// tell a tax paid on every launch from one stall paid once, and on a real
// capture it ranked a 63.81 ms cold start as 57.5% "dispatch overhead" while
// the idle findings in the same report said the per-launch component was 0.5%
// of it. Batching divides the first and recovers nothing of the second.
//
// The middle arm is the control: the same profile with no journal still fires,
// so the suppression in the first arm is the gap data doing work rather than
// the fixture failing to reach the finding at all.
func TestAdvice_DispatchOverheadIsNotASingleStall(t *testing.T) {
	tests := []struct {
		name         string
		smallGapNs   uint64
		stallNs      uint64
		withJournal  bool
		submission   bool
		wantFinding  bool
		wantBatching bool
	}{
		{name: "one stall, gaps measured", smallGapNs: 1_000, stallNs: 500_000, withJournal: true, wantFinding: false},
		{name: "one stall, no gap data", smallGapNs: 1_000, stallNs: 500_000, withJournal: false, wantFinding: true, wantBatching: false},
		// Spread idle, but the host was already ahead at every gap: there is no
		// submission cost, so the span is real and batching still is not the
		// remedy for it.
		{name: "spread idle, host ahead", smallGapNs: 10_000, stallNs: 10_000, withJournal: true, wantFinding: true, wantBatching: false},
		// Spread idle actually spent inside the launch call: the one shape that
		// earns the batching recommendation.
		{name: "spread idle, in submission", smallGapNs: 10_000, stallNs: 10_000, withJournal: true, submission: true, wantFinding: true, wantBatching: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cap := dispatchSpanCapture(t, 12, 1_000, tt.smallGapNs, tt.stallNs, tt.withJournal, tt.submission)
			report, err := Analyze(cap)
			if err != nil {
				t.Fatal(err)
			}
			var got *Item
			for i, item := range report.Items {
				if item.Rule == "host-dispatch" {
					got = &report.Items[i]
					break
				}
			}
			if (got != nil) != tt.wantFinding {
				t.Fatalf("dispatch overhead finding present = %v, want %v; items: %+v", got != nil, tt.wantFinding, report.Items)
			}
			if got == nil {
				return
			}
			// Only measured submission idle earns the batching remedy.
			mentionsBatching := strings.Contains(got.ActionableRecommendation, "Batch fine-grained launches")
			if mentionsBatching != tt.wantBatching {
				t.Errorf("recommendation names batching = %v, want %v: %s", mentionsBatching, tt.wantBatching, got.ActionableRecommendation)
			}
		})
	}
}

func TestAdviceHostDispatchClipsMatchedKernels(t *testing.T) {
	cap := &obsprofcore.Capture{
		Files: map[string][]byte{"capture-status.json": apiRecordsFile(t, map[int]uint64{1: 1000, 2: 9000})},
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
			Sample: []*profile.Sample{
				microKernelSample("crossing start", 1, 500, 1500, 1),
				microKernelSample("crossing stop", 1, 9000, 11000, 2),
				microKernelSample("deferred node", 1, 11000, 50000, 2),
				microKernelSample("unmatched", 1, 2000, 8000, 3),
			},
		},
	}
	report, err := Analyze(cap)
	if err != nil {
		t.Fatal(err)
	}
	for _, item := range report.Items {
		if item.Rule == "host-dispatch" {
			if !strings.Contains(item.Finding, "88.2%") ||
				!strings.Contains(item.Finding, "0.001 ms matched kernel activity inside span") {
				t.Errorf("dispatch finding = %q", item.Finding)
			}
			return
		}
	}
	t.Fatal("missing dispatch finding: deferred work lies outside the host span")
}

func TestAdviceHostDispatchSharedCorrelation(t *testing.T) {
	for _, stream := range []int{1, 2} {
		cap := &obsprofcore.Capture{
			Files: map[string][]byte{"capture-status.json": apiRecordsFile(t, map[int]uint64{1: 100, 2: 100100})},
			Profile: &profile.Profile{
				SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
				Sample: []*profile.Sample{
					microKernelSample("first node", 1, 100, 2100, 1),
					microKernelSample("second node", stream, 1000, 4000, 1),
					microKernelSample("ordinary", 1, 100100, 100500, 2),
					microKernelSample("unmatched", 1, 10000, 90000, 3),
				},
			},
		}
		var report Report
		streams, _ := timeline.Events(cap)
		auditHostDispatchOverhead(streams, timeline.APIRecords(cap), &report, captureIdleGaps(cap))
		if len(report.Items) != 1 {
			t.Fatalf("stream %d: got %d findings, want one", stream, len(report.Items))
		}
		finding := report.Items[0].Finding
		// The first API covers two overlapping node intervals. The union of
		// both nodes and the ordinary launch is 4300 ns, across two launches.
		if !strings.Contains(finding, "(2 launches, ") || !strings.HasSuffix(finding, ", 0.004 ms matched kernel activity inside span)") {
			t.Errorf("stream %d: %s, want two launches and 0.004 ms matched kernel activity inside span", stream, finding)
		}
	}
}
