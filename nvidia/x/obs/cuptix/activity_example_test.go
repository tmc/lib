package cuptix_test

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func ExampleLayoutError() {
	err := fmt.Errorf("collect: %w", &cuptix.LayoutError{
		Kind: cupti.ActivityKindMemcpy, NativeSize: 112, GoSize: 96,
	})
	var layout *cuptix.LayoutError
	if errors.As(err, &layout) {
		fmt.Println(layout.Kind, layout.NativeSize, layout.GoSize)
	}
	// Output: ActivityKindMemcpy 112 96
}

func ExampleActivityRecord() {
	r := cuptix.ActivityRecord{Start: 10, End: 25, Complete: true}
	if r.Complete {
		fmt.Println(r.End - r.Start)
	}
	// Output: 15
}

func ExampleActivityRecord_QueuedToSubmitted() {
	r := cuptix.ActivityRecord{Kind: cupti.ActivityKindConcurrentKernel, Queued: 10, Submitted: 25}
	ns, ok := r.QueuedToSubmitted()
	fmt.Println(ns, ok)
	// Output: 15 true
}

func ExampleActivityRecord_SubmittedToStart() {
	r := cuptix.ActivityRecord{Kind: cupti.ActivityKindConcurrentKernel, Submitted: 25, Start: 30}
	ns, ok := r.SubmittedToStart()
	fmt.Println(ns, ok)
	// Output: 5 true
}

func ExampleAttributePMSamples() {
	records := []cuptix.ActivityRecord{
		{
			Kind:     cupti.ActivityKindConcurrentKernel,
			Name:     "gemm",
			Start:    1000,
			End:      2000,
			Complete: true,
		},
	}
	samples := []cuptix.PMSample{
		{
			Index:          0,
			StartTimestamp: 1000,
			EndTimestamp:   2000,
			Values:         map[string]float64{"sm_busy": 85.0},
		},
	}
	attributed := cuptix.AttributePMSamples(records, samples)
	if len(attributed) > 0 {
		fmt.Printf("%s sm_busy=%.1f\n", attributed[0].KernelName, attributed[0].PMAverages["sm_busy"])
	}
	// Output:
	// gemm sm_busy=85.0
}
