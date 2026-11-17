package sass_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func ExamplePeakGPREvidence() {
	digest := strings.Repeat("1", 64)
	source := sass.EvidenceSource{
		Identity: sass.EvidenceIdentity{ArtifactDigest: digest, Entry: "kernel", Target: "sm_90", CompilerKey: digest, WorkloadKey: digest},
		Producer: "compiled fixture", Locator: "kernel record",
	}
	rec, err := sass.PeakGPREvidence(nil, source)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(rec.Available, rec.Number == nil)
	// Output: false true
}

func ExampleKernelResource_OccupancyEvidence() {
	digest := strings.Repeat("1", 64)
	source := sass.EvidenceSource{
		Identity: sass.EvidenceIdentity{ArtifactDigest: digest, Entry: "kernel", Target: "sm_90", CompilerKey: digest, WorkloadKey: digest},
		Producer: "compiled fixture", Locator: "kernel record",
	}
	k := sass.KernelResource{Name: "kernel", Registers: 32}
	rec, err := k.OccupancyEvidence(source, 128, 0, true)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(rec.Available, rec.Unit)
	// Output: true ratio
}
