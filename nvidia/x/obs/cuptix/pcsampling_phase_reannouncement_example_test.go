package cuptix_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func ExamplePhaseConfig() {
	modules := obsprofcore.NewModuleTracker()
	modules.Load("known image", 0x1000, "caller-verified-image-digest", obsprofcore.CodeFiles{})
	cfg := cuptix.PhaseConfig{
		Modules:        modules,
		MetadataLimits: obsprofcore.ReannouncementLimits{MaxEntries: 16, MaxBytes: 8192},
	}
	// Supply the sampling Config, phase Limits, context and workload when
	// calling CapturePhase. Metadata limits do not bound sampled PC counts.
	fmt.Println(cfg.MetadataLimits.MaxEntries)
	// Output: 16
}
