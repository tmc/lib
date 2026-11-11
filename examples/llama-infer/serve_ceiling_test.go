//go:build !tpu

package main

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
)

// TestServingCeilingUnknownIsLabelled checks that a device whose architecture
// has no cudaroofline ceiling gets no ceiling and a reason, and that its
// kernel spans then say the ceiling is unknown instead of silently carrying
// no roofline attributes.
func TestServingCeilingUnknownIsLabelled(t *testing.T) {
	tests := []struct {
		major, minor int
		wantCeiling  bool
	}{
		{12, 1, true},  // GB10
		{8, 9, true},   // Ada
		{10, 0, false}, // B200: no sm_100 ceiling
		{10, 3, false}, // GB300: no sm_103 ceiling
		{12, 0, false}, // RTX PRO 6000: no sm_120 ceiling
	}
	for _, tt := range tests {
		c, why := servingCeiling(tt.major, tt.minor)
		if (c != nil) != tt.wantCeiling {
			t.Errorf("servingCeiling(%d, %d) = %+v, %q; want ceiling %v", tt.major, tt.minor, c, why, tt.wantCeiling)
		}
		if c == nil && !strings.Contains(why, "sm_") {
			t.Errorf("servingCeiling(%d, %d): reason %q does not name the architecture", tt.major, tt.minor, why)
		}
	}

	_, why := servingCeiling(10, 3)
	s := &serveStep{rooflineUnavailable: why}
	spans := []cudaotlp.Span{
		{SpanID: "step", Start: 1, End: 10001, Attrs: map[string]any{"span_kind": cudaotlp.SpanKindStep}},
		{SpanID: "k", ParentID: "step", Start: 1, End: 5001, Attrs: map[string]any{"span_kind": cudaotlp.SpanKindKernel, "kernel.name": "ServeEmbed"}},
	}
	if err := s.enrichServingSpans(spans, serveShape{rows: 1}); err != nil {
		t.Fatal(err)
	}
	k := spans[1].Attrs
	if k["roofline.memory_ceiling_provenance"] != "unknown" || k["roofline.compute_ceiling_provenance"] != "unknown" {
		t.Errorf("kernel span = %v, want both ceiling provenances unknown", k)
	}
	if _, ok := k["roofline.dram_bw_utilization_pct"]; ok {
		t.Errorf("kernel span has a utilization with no ceiling: %v", k)
	}
}
