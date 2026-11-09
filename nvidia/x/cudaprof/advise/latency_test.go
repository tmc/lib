package advise

import (
	"strings"
	"testing"
)

func TestLatencyBoundKernels(t *testing.T) {
	// One step: a wide GEMV holding 70% of kernel time and a second kernel
	// holding the rest, launched with the grid under test.
	step := func(grid string, durNs uint64) []timedKernel {
		return []timedKernel{
			{name: "matmul_q8_0_preq_warp8_kernel", durNs: 70_000, grid: "4096,1,1"},
			{name: "indexer_topk_1024_kernel", durNs: durNs, grid: grid},
		}
	}
	tests := []struct {
		name    string
		kernels []timedKernel
		sms     int
		want    []string // nil means the rule must not fire
	}{
		{
			name:    "one_cta_at_30pct",
			kernels: step("1,1,1", 30_000),
			sms:     48,
			want:    []string{"30.0% of kernel time", "rank 2 of 2", "1 CTA(s) on 48 SMs", "47 stay idle"},
		},
		{
			name:    "partial_wave",
			kernels: step("1,64,1", 30_000),
			sms:     48,
			want:    []string{"64 CTAs on 48 SMs", "1.33 waves", "last wave runs 16 CTAs"},
		},
		{
			// Mutant: a last wave that nearly fills the device.
			name:    "nearly_full_last_wave",
			kernels: step("94,1,1", 30_000),
			sms:     48,
		},
		{
			// Mutant: the same kernel with four full waves.
			name:    "wide_grid",
			kernels: step("192,1,1", 30_000),
			sms:     48,
		},
		{
			// Mutant: one CTA, but a rounding error of the step.
			name:    "small_share",
			kernels: step("1,1,1", 2_000),
			sms:     48,
		},
		{
			// Mutant: no SM count, so no claim about idle SMs.
			name:    "no_sm_count",
			kernels: step("1,1,1", 30_000),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var ks []timedKernel
			for range 20 {
				ks = append(ks, tt.kernels...)
			}
			report, err := Analyze(streamCapture(ks, 500, tt.sms))
			if err != nil {
				t.Fatal(err)
			}
			var items []Item
			for _, item := range report.Items {
				if item.Rule == "latency-bound" {
					items = append(items, item)
				}
			}
			if tt.want == nil {
				if len(items) != 0 {
					t.Fatalf("latency-bound fired: %s", items[0].Finding)
				}
				return
			}
			if len(items) != 1 {
				t.Fatalf("got %d latency-bound findings, want 1", len(items))
			}
			item := items[0]
			if item.Severity != SeverityCost || item.Location.Kernel != "indexer_topk_1024_kernel" {
				t.Errorf("item = %s %q, want Cost on indexer_topk_1024_kernel", item.Severity, item.Location.Kernel)
			}
			if want := int64(20 * 30_000); item.DeviceTimeNanos != want {
				t.Errorf("device time = %d, want %d", item.DeviceTimeNanos, want)
			}
			for _, w := range tt.want {
				if !strings.Contains(item.Finding, w) {
					t.Errorf("finding missing %q: %s", w, item.Finding)
				}
			}
		})
	}
}
