package nvl72_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/nvl72"
)

func ExamplePlanMultiRackHierarchicalCollective() {
	spec := nvl72.MultiRackClusterSpec{
		NumRacks:             8,
		Rack:                 nvl72.GB300NVL72,
		IntraRackBWGBps:      900.0,
		InterRackRDMA_BWGBps: 100.0,
		EnableIBGDA:          true,
		EnableSHARPv4:        true,
		StragglerDeadlineNs:  50_000,
	}
	plan, err := nvl72.PlanMultiRackHierarchicalCollective(spec, 64<<20)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("gpus=%d depth=%d inter=%s dispatch=%s speedup>1=%v\n",
		plan.TotalGPUs,
		plan.SHARPTreeDepth,
		plan.InterRackAlgorithm,
		plan.DispatchMechanism,
		plan.SpeedupFactor > 1.0)
	// Output: gpus=576 depth=3 inter=quantum3_spectrumx_sharp_v4_tree dispatch=ibgda_gpu_mmio_wqe_doorbell speedup>1=true
}
