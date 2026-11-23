package advise

import (
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
)

func TestAuditDeviceCopies(t *testing.T) {
	const d2d = uint8(cupti.ActivityMemcpyKindDtod)
	const h2d = uint8(cupti.ActivityMemcpyKindHtod)
	for _, tc := range []struct {
		name string
		add  func(*obsjournaltest.Builder)
		bad  map[string]any
		want int64
		busy float64
	}{
		{name: "overlapping copies and kernels", want: 11, busy: 27},
		{
			name: "replay envelope blocks exposed time inside it",
			add: func(b *obsjournaltest.Builder) {
				b.GraphTrace(0, 26, 34, 3, 10)
			},
			want: 6, busy: 29,
		},
		{
			name: "all copies overlap other work",
			add: func(b *obsjournaltest.Builder) {
				b.Kernel(14, 33, 10)
			},
		},
		{
			name: "device clock ambiguity",
			add: func(b *obsjournaltest.Builder) {
				b.KernelOn(1, 1, 20, 22, 10)
			},
		},
		{
			name: "invalid kernel timestamp",
			add: func(b *obsjournaltest.Builder) {
				b.Kernel(0, 24, 10)
			},
		},
		{name: "failed", bad: map[string]any{"capture_success": false}},
		{name: "incomplete", bad: map[string]any{"run_completeness": "partial"}},
		{name: "lossy", bad: map[string]any{"dropped_records": 1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := obsjournaltest.New()
			b.Kernel(10, 20, 1)
			memcpy(b, 15, 25, 96, d2d, 1, 2, 0)
			memcpy(b, 22, 30, 128, d2d, 2, 3, 0)
			memcpy(b, 26, 32, 64, d2d, 1, 4, 0)
			memcpy(b, 27, 28, 2, h2d, 2, 5, 0)
			b.Kernel(35, 40, 6)
			if tc.add != nil {
				tc.add(b)
			}
			status := obsjournaltest.CompleteStatus()
			for field, value := range tc.bad {
				status[field] = value
			}
			cap := testCapture(map[string][]byte{"capture.journal": b.Finalize()}, status)
			var report Report
			auditRetainedTimeline(cap, &report)
			if tc.want == 0 {
				if len(report.Items) != 0 {
					t.Fatalf("unqualified copy finding: %+v", report.Items)
				}
				return
			}
			if len(report.Items) != 1 {
				t.Fatalf("got %d findings, want one", len(report.Items))
			}
			got := report.Items[0]
			if got.Rule != "device-copy-only" || got.EvidenceLevel != EvidenceObserved ||
				got.DeviceTimeNanos != tc.want || got.HostTimeNanos != 0 ||
				math.Abs(got.ShareOfProfile-100*float64(tc.want)/tc.busy) > 1e-12 ||
				!strings.Contains(got.Finding, "3 timed device-to-device copies recorded 288 payload bytes") {
				t.Fatalf("unexpected finding: %+v", got)
			}
			wantBound := GapBound{Term: "memcpy", TermDeltaNanos: 30 * ms, BoundNanos: tc.want}
			if bound := gapBound(got, testBaseline{}); bound == nil || *bound != wantBound {
				t.Fatalf("copy baseline bound = %+v, want %+v", bound, wantBound)
			}
		})
	}
}
