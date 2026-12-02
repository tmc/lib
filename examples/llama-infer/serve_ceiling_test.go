//go:build !tpu

package main

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// TestServingCeilingUnknownIsLabelled checks that a device whose architecture
// has no cudaroofline ceiling gets no ceiling and a reason, and that its
// kernel spans then say the ceiling is unknown instead of silently carrying
// no roofline attributes.
//
// The span check uses unknownServingDevice, which no ceiling table can
// list, so it does not start passing a real product through the
// labelling path when that product's ceiling is recorded.
func TestServingCeilingUnknownIsLabelled(t *testing.T) {
	tests := []struct {
		name         string
		major, minor int
		wantCeiling  bool
	}{
		{"NVIDIA GB10", 12, 1, true},
		{"NVIDIA L4", 8, 9, true},
		{"NVIDIA H200", 9, 0, true},
		{"NVIDIA L4", 9, 0, false},   // the name and the capability disagree
		{"NVIDIA L40S", 8, 9, false}, // no entry, and sm_89 is three products
		{"NVIDIA B200", 10, 0, false},
		{"NVIDIA GB300", 10, 3, true}, // measured in obsmodel since 46fea4ae3a
		{"NVIDIA GB300", 10, 0, false},
		{"NVIDIA RTX PRO 6000 Blackwell", 12, 0, false},
		{unknownServingDevice.name, unknownServingDevice.major, unknownServingDevice.minor, false},
	}
	for _, tt := range tests {
		c, why := servingCeiling(tt.name, tt.major, tt.minor)
		if (c != nil) != tt.wantCeiling {
			t.Errorf("servingCeiling(%q, %d, %d) = %+v, %q; want ceiling %v", tt.name, tt.major, tt.minor, c, why, tt.wantCeiling)
		}
		if c == nil && !strings.Contains(why, "sm_") {
			t.Errorf("servingCeiling(%q, %d, %d): reason %q does not name the architecture", tt.name, tt.major, tt.minor, why)
		}
	}

	d := unknownServingDevice
	c, why := servingCeiling(d.name, d.major, d.minor)
	if c != nil || why == "" {
		t.Fatalf("servingCeiling(%q, %d, %d) = %+v, %q; want no ceiling and a reason", d.name, d.major, d.minor, c, why)
	}
	s := &serveStep{rooflineUnavailable: why}
	spans := []cudaprof.Span{
		{SpanID: "step", Start: 1, End: 10001, Attrs: map[string]any{"span_kind": cudaprof.SpanKindStep}},
		{SpanID: "k", ParentID: "step", Start: 1, End: 5001, Attrs: map[string]any{"span_kind": cudaprof.SpanKindKernel, "kernel.name": "ServeEmbed"}},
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

// unknownServingDevice is a device no product has: compute capability 9.9
// is not an architecture, so it has no device or architecture ceiling.
var unknownServingDevice = struct {
	name         string
	major, minor int
}{"Example GPU without a ceiling", 9, 9}
