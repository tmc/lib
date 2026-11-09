package cudaotlp

import (
	"math"
	"strings"
	"testing"
)

// coverageSpans returns a 100 ms session with two 40 ms steps 20 ms apart
// and a host span of wall ns between them, stretched to fill stretch ns.
func coverageSpans(wall, stretch int64) []Span {
	host := map[string]any{"span_kind": "host", "host.wall_duration_ns": wall}
	return []Span{
		{SpanID: "s", Name: "session", Start: 0, End: 100e6, Attrs: map[string]any{}},
		{SpanID: "a", ParentID: "s", Name: "step.0", Start: 0, End: 40e6},
		{SpanID: "h", ParentID: "s", Name: "host", Start: 40e6, End: 40e6 + uint64(max(stretch, 1)), Attrs: host},
		{SpanID: "b", ParentID: "s", Name: "step.1", Start: 60e6, End: 100e6},
		{SpanID: "k", ParentID: "a", Name: "kernel", Start: 0, End: 100e6}, // a grandchild counts nothing
	}
}

func TestCheckSessionCoverage(t *testing.T) {
	tests := []struct {
		name    string
		spans   []Span
		want    float64
		wantErr string
	}{
		{"covered", coverageSpans(19e6, 19e6), 0.99, ""},
		// The mutation: a 10 ms sleep no span measures.
		{"unspanned sleep", coverageSpans(9e6, 9e6), 0.89, "below 0.9500"},
		{"stretched host span", coverageSpans(9e6, 20e6), 0, "more than its measured"},
		{"no wall time", coverageSpans(0, 19e6), 0, "no positive host.wall_duration_ns"},
		{"overlapping steps", []Span{
			{SpanID: "s", Name: "session", Start: 0, End: 100e6},
			{SpanID: "a", ParentID: "s", Start: 0, End: 60e6},
			{SpanID: "b", ParentID: "s", Start: 20e6, End: 80e6},
		}, 0.80, "below"},
		{"no session", []Span{{SpanID: "a", ParentID: "x", Start: 0, End: 1}}, 0, "no session span"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, err := CheckSessionCoverage(tt.spans, 0.95)
			if tt.wantErr == "" && err != nil || tt.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tt.wantErr)) {
				t.Fatalf("err %v, want %q", err, tt.wantErr)
			}
			if tt.want != 0 && math.Abs(c.Ratio-tt.want) > 1e-9 {
				t.Errorf("ratio %v, want %v", c.Ratio, tt.want)
			}
		})
	}
	spans := coverageSpans(19e6, 19e6)
	if _, err := CheckSessionCoverage(spans, 0.95); err != nil {
		t.Fatal(err)
	}
	a := spans[0].Attrs
	if a["session.child_coverage"] != 0.99 || a["session.child_coverage_pct"] != 99.0 || a["session.gpu_step_ns"] != int64(80e6) ||
		a["session.host_wall_ns"] != int64(19e6) || a["session.uncovered_ns"] != int64(1e6) {
		t.Errorf("session attributes %v", a)
	}
}
