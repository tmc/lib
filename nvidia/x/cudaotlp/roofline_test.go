package cudaotlp

import (
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
)

func ExampleEnrichKernelSpan() {
	c := RooflineCeiling{Architecture: "sm_89", Residency: "device", PeakMemoryGBps: 300, PeakTFLOPS: 30, MemoryProvenance: "unverified", ComputeProvenance: "unverified"}
	s := Span{Start: 1, End: 10001}
	_ = EnrichKernelSpan(&s, KernelCost{Bytes: 3000}, c)
	fmt.Println(s.Attrs["roofline.bytes"], s.Attrs["occupancy.available"])
	// Output: 3000 false
}

func TestEnrichKernelSpan(t *testing.T) {
	c := RooflineCeiling{Architecture: "sm_89", Residency: "device", PeakMemoryGBps: 300, PeakTFLOPS: 30, MemoryProvenance: "unverified", ComputeProvenance: "unverified"}
	for _, resources := range []bool{false, true} {
		cost := KernelCost{Bytes: 3000, FLOPs: 6000, ThreadsPerBlock: 256}
		if resources {
			cost.Resource = &cudaoccupancy.KernelResource{Registers: 32}
		}
		s := Span{Start: 1, End: 10001}
		if err := EnrichKernelSpan(&s, cost, c); err != nil {
			t.Fatal(err)
		}
		if s.Attrs["roofline.achieved_dram_gbps"] != .3 {
			t.Fatalf("wrong throughput: %v", s.Attrs)
		}
		_, hasRegs := s.Attrs["occupancy.registers_per_thread"]
		if hasRegs != resources {
			t.Fatal("invented or lost resource evidence")
		}
	}
	if err := EnrichKernelSpan(&Span{}, KernelCost{Bytes: 1}, c); err == nil {
		t.Fatal("accepted zero duration")
	}
}

func ExampleRollupKernelBytes() {
	spans := []Span{
		{SpanID: "step", Start: 1, End: 1001, Attrs: map[string]any{"span_kind": SpanKindStep}},
		{SpanID: "kernel", ParentID: "step", Attrs: map[string]any{"span_kind": SpanKindKernel, "roofline.bytes": uint64(300)}},
	}
	_ = RollupKernelBytes(spans, 300)
	fmt.Println(spans[0].Attrs["step.dram_bytes"])
	// Output: 300
}

func TestRooflineClassification(t *testing.T) {
	ceiling := RooflineCeiling{Architecture: "sm_89", Residency: "device", PeakMemoryGBps: 300, PeakTFLOPS: 30, MemoryProvenance: "unverified", ComputeProvenance: "unverified"}
	for _, tc := range []struct {
		name             string
		bytes, flops, ns uint64
		bound            string
	}{
		{"memory", 30000, 30000, 10000, "memory_bound"},
		{"compute", 1000, 10000000, 10000, "compute_bound"},
		{"launch", 300, 300, 1000, "launch_latency_bound"},
		{"above", 4000000, 4000000, 10000, "above_ceiling"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := Span{Start: 1, End: 1 + tc.ns}
			if err := EnrichKernelSpan(&s, KernelCost{Bytes: tc.bytes, FLOPs: tc.flops}, ceiling); err != nil {
				t.Fatal(err)
			}
			if s.Attrs["roofline.bound"] != tc.bound {
				t.Fatalf("got %v want %s", s.Attrs["roofline.bound"], tc.bound)
			}
		})
	}
}

func TestRollupLayerAndStep(t *testing.T) {
	spans := []Span{
		{SpanID: "step", Start: 1, End: 1001, Attrs: map[string]any{"span_kind": SpanKindStep}},
		{SpanID: "layer", ParentID: "step", Start: 1, End: 501, Attrs: map[string]any{"span_kind": SpanKindLayer}},
		{SpanID: "kernel", ParentID: "layer", Attrs: map[string]any{"span_kind": SpanKindKernel, "roofline.bytes": uint64(300)}},
		{SpanID: "child", ParentID: "kernel", Attrs: map[string]any{"span_kind": SpanKindIKETStage, "roofline.bytes": uint64(999)}},
	}
	if err := RollupKernelBytes(spans, 300); err != nil {
		t.Fatal(err)
	}
	for _, i := range []int{0, 1} {
		if spans[i].Attrs["step.dram_bytes"] != uint64(300) {
			t.Fatal("missing rollup or double counted child")
		}
	}
	if spans[1].Attrs["step.achieved_dram_gbps"] != .6 {
		t.Fatal("layer bandwidth uses wrong duration")
	}
}
