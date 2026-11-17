package iket_test

import (
	"fmt"
	"time"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

func ExampleNewCUPTIActivityCapture() {
	// Set ExclusiveOwnership only when the application controls CUPTI activity
	// registration and enable/disable APIs, including other profiling libraries.
	provider, err := iket.NewCUPTIActivityCapture(iket.CUPTIActivityCaptureConfig{
		Activities: cuptix.ActivityConfig{
			Kinds:       []cupti.ActivityKind{cupti.ActivityKindConcurrentKernel},
			BufferBytes: 64 << 10, MaxBuffers: 4, MaxRecords: 1024,
		},
		CollectionWindow:   100 * time.Millisecond,
		ExclusiveOwnership: true,
	})
	// Construction validates configuration; Trigger performs native admission.
	fmt.Println(provider != nil, err)
	// Output: true <nil>
}
