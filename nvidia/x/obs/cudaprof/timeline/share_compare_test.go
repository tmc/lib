package timeline

import (
	"fmt"
	"math"
	"testing"
)

func TestCompareKernelShares(t *testing.T) {
	for _, tc := range []struct {
		name      string
		config    *GraphNodeSamplingConfig
		other     string
		delta     float64
		wantError bool
	}{
		{"observed", &GraphNodeSamplingConfig{32, 4, 32}, "b", .8, false},
		{"kernel sets differ", &GraphNodeSamplingConfig{32, 4, 32}, "c", 50.8, false},
		{"missing provenance", nil, "b", 0, true},
		{"zero window", &GraphNodeSamplingConfig{32, 0, 32}, "b", 0, true},
		{"zero total", &GraphNodeSamplingConfig{32, 4, 0}, "b", 0, true},
		{"disabled", &GraphNodeSamplingConfig{1, 4, 32}, "b", 0, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			records := func(config *GraphNodeSamplingConfig, a int64, other string) Records {
				return Records{
					Journals: []Journal{{Name: "j", GraphNodeSampling: config}},
					Activities: []Activity{
						{Journal: "j", Name: " a ", Subtype: "kernel", GraphNodeID: 1, Correlation: 1, Start: 1, End: 1 + a},
						{Journal: "j", Name: other, Subtype: "kernel", GraphNodeID: 2, Correlation: 1, Start: 1, End: 10001 - a},
						{Journal: "j", Name: "eager", Subtype: "kernel", Start: 1, End: 1000000},
					},
				}
			}
			got, err := CompareKernelShares(records(nil, 5000, "b"), records(tc.config, 4920, tc.other))
			if (err != nil) != tc.wantError {
				t.Fatalf("comparison = %+v, %v", got, err)
			}
			if tc.wantError {
				return
			}
			if math.Abs(got.MaxDeltaPP-tc.delta) > 1e-9 || math.Abs(got.L1DeltaPP-2*tc.delta) > 1e-9 {
				t.Errorf("unexpected deltas %+v", got)
			}
			if (len(got.Missing) == 1 && len(got.Extra) == 1) != (tc.other != "b") {
				t.Errorf("unexpected kernel sets %+v", got)
			}
		})
	}
}

func ExampleCompareKernelShares() {
	node := Activity{Journal: "capture", Subtype: "kernel", Name: "gemm", GraphNodeID: 1, Correlation: 7, Start: 1, End: 11}
	full := Records{Journals: []Journal{{Name: "capture"}}, Activities: []Activity{node}}
	sampled := Records{
		Journals: []Journal{{Name: "capture", GraphNodeSampling: &GraphNodeSamplingConfig{
			SampleEvery: 32, SampleWindow: 4, TotalLaunches: 32,
		}}},
		Activities: []Activity{node},
	}
	result, err := CompareKernelShares(full, sampled)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("%s: %.1f pp delta\n", result.Kernels[0].Kernel, result.MaxDeltaPP)
	// Output:
	// gemm: 0.0 pp delta
}
