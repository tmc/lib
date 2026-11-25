package timeline

import (
	"math"
	"testing"
)

// The endpoints encode the reported GB300 C1–C32 idle ceiling. These
// are constructed intervals and do not substitute for a native journal.
func TestInGraphIdleCeilingFixture(t *testing.T) {
	const start = 1_000_000
	const span = 1_000_000
	for _, tt := range []struct {
		name string
		gap  int64
		pct  float64
	}{
		{"C1", 6_000, 0.6},
		{"C32", 11_000, 1.1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			nodes := []Activity{
				{GraphID: 1, Correlation: 1, Start: start, End: start + 500_000},
				{GraphID: 1, Correlation: 1, Start: start + 100_000, End: start + 400_000},
				{GraphID: 1, Correlation: 1, Start: start + 500_000 + tt.gap, End: start + span},
			}
			got := AnalyzeInGraphIdle("node", nodes, func(Activity) string { return tt.name })
			if got.Status != "measured" || len(got.Buckets) != 1 {
				t.Fatalf("summary = %+v, want one measured bucket", got)
			}
			b := got.Buckets[0]
			if b.BatchBucket != tt.name || b.Replays != 1 || b.SpanMeanNS != span ||
				b.ActiveMeanNS != span-tt.gap || b.IdleMeanNS != tt.gap ||
				math.Abs(b.IdlePct-tt.pct) > 1e-9 || b.GapCountMean != 1 ||
				b.GapMedianNS != tt.gap || b.GapP95NS != tt.gap {
				t.Fatalf("bucket = %+v, want %s gap %d ns (%.1f%%)", b, tt.name, tt.gap, tt.pct)
			}
		})
	}
}

func TestInGraphIdleGraphEnvelopeUnavailable(t *testing.T) {
	r := Records{Graphs: []Activity{{GraphID: 1, Start: 1, End: 2}}}
	got := r.InGraphIdle()
	const want = "unavailable (graph-level capture; use --graph-trace=node)"
	if got.Status != "unavailable" || got.Reason != want || len(got.Buckets) != 0 {
		t.Fatalf("summary = %+v, want %q", got, want)
	}
}
