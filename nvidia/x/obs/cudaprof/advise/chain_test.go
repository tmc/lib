package advise

import (
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
	// timedKernel is one launch of a synthetic kernel stream.
)

type timedKernel struct {
	name  string
	durNs uint64
	grid  string
}

// streamCapture lays kernels out back to back on stream 1, gapNs apart, as
// per-launch profile samples carrying device timestamps.
func streamCapture(kernels []timedKernel, gapNs uint64, smCount int) *obsprofcore.Capture {
	var samples []*profile.Sample
	start := uint64(1_000_000)
	for i, k := range kernels {
		s := microKernelSample(k.name, 1, start, start+k.durNs, i+1)
		if k.grid != "" {
			s.Label["grid"] = []string{k.grid}
			s.Label["block"] = []string{"256,1,1"}
		}
		samples = append(samples, s)
		start += k.durNs + gapNs
	}
	cap := &obsprofcore.Capture{
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
			Sample:     samples,
		},
	}
	if smCount > 0 {
		cap.SystemInfo = &obsprofcore.SystemInfo{GPUName: "NVIDIA GB10", SMArch: "sm_121", SMCount: smCount}
	}
	return cap
}

// hcPreSteps builds steps decode steps of ds4's old HC pre chain: sites
// occurrences per step of norm -> cast -> GEMV -> split, each site followed
// by the long kernel that consumes it. between, when set, is launched inside
// every occurrence after the cast.
func hcPreSteps(steps, sites int, between *timedKernel) []timedKernel {
	var ks []timedKernel
	for range steps {
		for range sites {
			ks = append(ks,
				timedKernel{name: "rms_norm_plain_kernel", durNs: 3_000},
				timedKernel{name: "f32_to_f16_kernel", durNs: 2_000})
			if between != nil {
				ks = append(ks, *between)
			}
			ks = append(ks,
				timedKernel{name: "internal::gemvx::kernel", durNs: 5_000},
				timedKernel{name: "hc_split_weighted_sum_norm_fused_kernel", durNs: 3_000},
				timedKernel{name: "matmul_q8_0_preq_warp8_kernel", durNs: 50_000})
		}
	}
	return ks
}

func chainItems(r *Report) []Item {
	var out []Item
	for _, item := range r.Items {
		if item.Rule == "chain-fusion" {
			out = append(out, item)
		}
		for _, p := range item.Patterns {
			if p.Rule == "chain-fusion" {
				out = append(out, p)
			}
		}
	}
	return out
}

func TestKernelChainFusion(t *testing.T) {
	long := timedKernel{name: "attention_decode_mixed_kernel", durNs: 20_000}
	var shuffled []timedKernel
	names := []string{"rms_norm_plain_kernel", "f32_to_f16_kernel", "internal::gemvx::kernel", "hc_split_weighted_sum_norm_fused_kernel"}
	for i := range 40 {
		// Rotate the order each occurrence: no three-kernel sequence
		// recurs often enough to be a chain.
		for j := range names {
			shuffled = append(shuffled, timedKernel{name: names[(i+j*(i%3+1))%len(names)], durNs: 3_000})
		}
		shuffled = append(shuffled, timedKernel{name: "matmul_q8_0_preq_warp8_kernel", durNs: 50_000})
	}
	tests := []struct {
		name      string
		kernels   []timedKernel
		wantChain string // "" means the rule must not fire
		wantCount string
	}{
		{
			name:      "hc_pre_chain",
			kernels:   hcPreSteps(2, 43, nil),
			wantChain: "rms_norm_plain_kernel -> f32_to_f16_kernel -> internal::gemvx::kernel -> hc_split_weighted_sum_norm_fused_kernel",
			wantCount: "ran 86 times",
		},
		{
			// A long kernel between the cast and the GEMV leaves runs of
			// two short kernels: no chain.
			name:    "broken_by_long_kernel",
			kernels: hcPreSteps(2, 43, &long),
		},
		{
			name:    "too_few_repeats",
			kernels: hcPreSteps(1, minChainRepeats-1, nil),
		},
		{
			name:    "no_recurring_order",
			kernels: shuffled,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			report, err := Analyze(streamCapture(tt.kernels, 1_000, 0))
			if err != nil {
				t.Fatal(err)
			}
			items := chainItems(report)
			if tt.wantChain == "" {
				if len(items) != 0 {
					t.Fatalf("chain-fusion fired on a capture with no recurring chain: %q", items[0].Finding)
				}
				return
			}
			if len(items) != 1 {
				t.Fatalf("got %d chain-fusion findings, want 1: %+v", len(items), items)
			}
			item := items[0]
			if item.Location.Kernel != tt.wantChain {
				t.Errorf("chain = %q, want %q", item.Location.Kernel, tt.wantChain)
			}
			if item.Severity != SeverityCost {
				t.Errorf("severity = %s, want %s", item.Severity, SeverityCost)
			}
			for _, want := range []string{tt.wantCount, "removes 258 launches", "measured gaps", "floor"} {
				if !strings.Contains(item.Finding, want) {
					t.Errorf("finding missing %q: %s", want, item.Finding)
				}
			}
			if !strings.Contains(item.ActionableRecommendation, "buffer identity was not checked") {
				t.Errorf("recommendation does not name the missing evidence: %s", item.ActionableRecommendation)
			}
			// 86 occurrences x (3 gaps of 1 us + 3 launches x 2 us floor).
			if want := int64(86 * (3*1_000 + 3*2_000)); item.DeviceTimeNanos != want {
				t.Errorf("predicted saving = %d ns, want %d", item.DeviceTimeNanos, want)
			}
		})
	}
}

func TestKernelChainGraphReplayBoundaries(t *testing.T) {
	for _, test := range []struct {
		name    string
		nodes   []string
		want    string
		unkeyed bool
	}{
		{name: "two_node_replays", nodes: []string{"producer", "consumer"}},
		{name: "within_replay", nodes: []string{"norm", "cast", "project", "split"}, want: "norm -> cast -> project -> split"},
		{name: "unkeyed_replays", nodes: []string{"norm", "cast", "project", "split"}, unkeyed: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			var launches []timedKernel
			for range 2 * minChainRepeats {
				for _, name := range test.nodes {
					launches = append(launches, timedKernel{name: name, durNs: 2_000})
				}
			}
			cap := streamCapture(launches, 1_000, 0)
			for i, sample := range cap.Profile.Sample {
				sample.NumLabel["graph_id"] = []int64{7}
				correlation := int64(i/len(test.nodes) + 1)
				if test.unkeyed {
					correlation = 0
				}
				sample.NumLabel["correlation"] = []int64{correlation}
			}

			report, err := Analyze(cap)
			if err != nil {
				t.Fatal(err)
			}
			items := chainItems(report)
			if test.want == "" {
				if len(items) != 0 {
					t.Fatalf("unproven chain: %s", items[0].Finding)
				}
				return
			}
			if len(items) != 1 || items[0].Location.Kernel != test.want {
				t.Fatalf("want only %q within one replay, got %+v", test.want, items)
			}
		})
	}
}

func TestKernelChainAdjacency(t *testing.T) {
	for _, tc := range []struct {
		name        string
		gap         uint64
		interrupt   string
		otherDevice bool
		want        int
	}{
		{name: "short gap", gap: chainKernelNs - 1, want: 1},
		{name: "long gap", gap: chainKernelNs},
		{name: "million nanoseconds", gap: 1_000_000},
		{name: "copy", gap: 1_000, interrupt: "memcpy"},
		{name: "overlap", gap: 1_000, interrupt: "overlap"},
		{name: "other journal", gap: 1_000, interrupt: "journal"},
		{name: "other device", gap: 1_000, otherDevice: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var launches []timedKernel
			for range minChainRepeats {
				launches = append(launches,
					timedKernel{name: "prepare", durNs: 2_000},
					timedKernel{name: "compute", durNs: 3_000},
					timedKernel{name: "finish", durNs: 4_000},
					timedKernel{name: "long", durNs: 30_000},
				)
			}
			cap := streamCapture(launches, tc.gap, 0)
			var samples []*profile.Sample
			for i, sample := range cap.Profile.Sample {
				if i%4 == 1 {
					start := sample.NumLabel["start"][0]
					switch tc.interrupt {
					case "memcpy":
						copy := microKernelSample("copy", 1, uint64(start-500), uint64(start-1), i+1)
						copy.Label["subtype"] = []string{"memcpy"}
						samples = append(samples, copy)
					case "overlap":
						sample.NumLabel["start"][0] -= 1_001
					case "journal":
						sample.Label["journal"] = []string{"another process"}
					}
					if tc.otherDevice {
						sample.NumLabel["device"] = []int64{1}
					}
				}
				samples = append(samples, sample)
			}
			cap.Profile.Sample = samples
			var report Report
			auditKernelChains(cap, &report)
			items := chainItems(&report)
			if len(items) != tc.want {
				t.Fatalf("chain findings = %+v, want %d", items, tc.want)
			}
		})
	}
}
