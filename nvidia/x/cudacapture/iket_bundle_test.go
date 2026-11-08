package cudacapture_test

import (
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/nccldev"
)

func buildBundleTestTrace() *iket.Trace {
	tr := &cudaprofile.Trace{
		Events: []cudaprofile.Event{
			{Start: 1000, End: 11000, Block: 0, Warp: 0, ID: 1},
			{Start: 12000, End: 32000, Block: 0, Warp: 0, ID: 2},
			{Start: 32500, End: 32500, Block: 0, Warp: 0, ID: 3},
		},
	}
	names := map[uint16]string{
		1: "tma_load",
		2: "mma_compute",
		3: "gin_signal_sent",
	}
	it, err := iket.FromSpanTrace(tr, "megakernel_step", [3]int{1, 1, 1}, [3]int{128, 1, 1}, names)
	if err != nil {
		panic(err)
	}
	return it
}

func TestSummarizeIKETBundle(t *testing.T) {
	trace := buildBundleTestTrace()
	dag, err := iket.NewDAG("step_dag")
	if err != nil {
		t.Fatalf("NewDAG: %v", err)
	}
	if err := dag.AddEdge("tma_load", "mma_compute", "tile", "mbarrier"); err != nil {
		t.Fatalf("AddEdge: %v", err)
	}
	model, err := cudaroofline.NewModel("sm_121a", cudaroofline.DeviceResident)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	work := map[string]cudaroofline.RegionWork{
		"tma_load":    {FLOPs: 0, Bytes: 2_000_000},
		"mma_compute": {FLOPs: 500_000_000, Bytes: 2_000_000},
	}
	validGIN := &nccldev.GinDescriptor{
		WindowIndex:  0,
		Context:      0,
		SignalCount:  2,
		CounterCount: 2,
	}

	tests := []struct {
		name     string
		trace    *iket.Trace
		dag      *iket.DAG
		model    *cudaroofline.Model
		work     map[string]cudaroofline.RegionWork
		ginDesc  *nccldev.GinDescriptor
		wantErr  bool
		wantPts  int
		wantViol int
	}{
		{
			name:    "full_valid_bundle",
			trace:   trace,
			dag:     dag,
			model:   model,
			work:    work,
			ginDesc: validGIN,
			wantPts: 2,
		},
		{
			name:  "trace_only_without_optional_inputs",
			trace: trace,
		},
		{
			name:    "nil_trace",
			trace:   nil,
			wantErr: true,
		},
		{
			name:    "invalid_gin_descriptor",
			trace:   trace,
			ginDesc: &nccldev.GinDescriptor{WindowIndex: -1},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			sum, err := cudacapture.SummarizeIKETBundle(tc.trace, tc.dag, tc.model, tc.work, tc.ginDesc)
			if (err != nil) != tc.wantErr {
				t.Fatalf("SummarizeIKETBundle() error = %v, wantErr %v", err, tc.wantErr)
			}
			if tc.wantErr {
				return
			}
			if got, want := len(sum.RooflinePoints), tc.wantPts; got != want {
				t.Errorf("len(RooflinePoints) = %d, want %d", got, want)
			}
			if got, want := sum.DAGViolations, tc.wantViol; got != want {
				t.Errorf("DAGViolations = %d, want %d", got, want)
			}
			if got, want := sum.HasGINDescriptor, tc.ginDesc != nil; got != want {
				t.Errorf("HasGINDescriptor = %v, want %v", got, want)
			}
		})
	}
}

func ExampleSummarizeIKETBundle() {
	trace := buildBundleTestTrace()
	dag, err := iket.NewDAG("step_dag")
	if err != nil {
		panic(err)
	}
	if err := dag.AddEdge("tma_load", "mma_compute", "tile", "mbarrier"); err != nil {
		panic(err)
	}
	model, err := cudaroofline.NewModel("sm_121a", cudaroofline.DeviceResident)
	if err != nil {
		panic(err)
	}
	work := map[string]cudaroofline.RegionWork{
		"tma_load":    {FLOPs: 0, Bytes: 2_000_000},
		"mma_compute": {FLOPs: 500_000_000, Bytes: 2_000_000},
	}
	ginDesc := &nccldev.GinDescriptor{WindowIndex: 0, Context: 0, SignalCount: 2, CounterCount: 2}

	sum, err := cudacapture.SummarizeIKETBundle(trace, dag, model, work, ginDesc)
	if err != nil {
		panic(err)
	}
	fmt.Printf("kernel=%s regions=%d ranges=%d markers=%d violations=%d pts=%d gin=%v\n",
		sum.KernelName, sum.TotalRegions, sum.TotalRanges, sum.TotalMarkers,
		sum.DAGViolations, len(sum.RooflinePoints), sum.HasGINDescriptor)
	// Output:
	// kernel=megakernel_step regions=3 ranges=2 markers=1 violations=0 pts=2 gin=true
}
