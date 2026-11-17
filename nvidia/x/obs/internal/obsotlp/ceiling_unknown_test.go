package obsotlp

import (
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

// TestKernelSpanCeilingUnknown checks that a kernel span from a device whose
// SystemInfo names no ceiling is not scored against L4's 261.6 GB/s and
// 80.08 TFLOPS: the percentages and bound are absent and the span says the
// ceilings are unknown.
func TestKernelSpanCeilingUnknown(t *testing.T) {
	records := []cuptix.ActivityRecord{
		{Kind: cupti.ActivityKindExternalCorrelation, ExternalKind: cupti.ExternalCorrelationKindCustom0, CorrelationID: 1, ExternalID: 1},
		{
			Kind: cupti.ActivityKindConcurrentKernel, Name: "_Z4copyPf", DisplayName: "copy(float*)",
			CorrelationID: 1, Start: 1_000_000, End: 1_001_000, StreamID: 7,
			Grid: [3]int32{132, 1, 1}, Block: [3]int32{256, 1, 1},
		},
	}
	read, write := int64(2_740_480), int64(0)
	tests := []struct {
		name        string
		sys         OTLPSystemInfo
		wantPct     bool
		wantUnknown bool
	}{
		{"no ceiling", OTLPSystemInfo{GPUName: "NVIDIA H200", SMArch: "sm_90a"}, false, true},
		{"device ceiling", OTLPSystemInfo{GPUName: "NVIDIA H200", SMArch: "sm_90a", CeilingDRAMGBps: 2740.48, CeilingBF16TFLOPS: 778}, true, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			spans, err := ActivitySpans(records, map[uint64]map[string]string{1: {"step": "decode_0", "op": "copy"}}, CaptureOptions{
				TraceID:    DeterministicTraceID("ceiling-unknown"),
				CaptureID:  "cap",
				Pass:       PassTimeline,
				Engine:     "cu",
				SystemInfo: tt.sys,
				Counters: map[string]KernelCounters{
					"copy|132,1,1": {DRAMReadBytes: &read, DRAMWriteBytes: &write, Flops: 1_000_000},
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			var k *Span
			for i := range spans {
				if spans[i].Attrs["span_kind"] == SpanKindKernel {
					k = &spans[i]
				}
			}
			if k == nil {
				t.Fatal("no kernel span")
			}
			if k.Attrs["achieved_gbps"] == nil {
				t.Fatalf("kernel span has no achieved_gbps: %v", k.Attrs)
			}
			for _, key := range []string{"pct_mem_ceiling", "pct_compute_ceiling", "bound"} {
				if _, ok := k.Attrs[key]; ok != tt.wantPct {
					t.Errorf("%s present = %v (%v), want %v", key, ok, k.Attrs[key], tt.wantPct)
				}
			}
			for _, key := range []string{"roofline.memory_ceiling_provenance", "roofline.compute_ceiling_provenance"} {
				if got := k.Attrs[key] == "unknown"; got != tt.wantUnknown {
					t.Errorf("%s = %v, want unknown = %v", key, k.Attrs[key], tt.wantUnknown)
				}
			}
		})
	}
}
