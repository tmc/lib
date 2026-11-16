package nvl72_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/nvl72"
)

func ExampleCompileRackEPMegakernel() {
	plan, err := nvl72.CompileRackEPMegakernel(nvl72.RackEPMegakernelConfig{
		Name:          "vr_rack_ep",
		Generation:    nvl72.GenVeraRubinNVL72,
		NumRacks:      2,
		TokensPerRank: 64,
		HiddenSize:    4096,
		TopK:          8,
		TotalExperts:  288,
	})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("arch=%s gpus=%d ctas=%d (%d+%d+%d) speedup>1=%v\n",
		plan.TargetArch, plan.TotalGPUs, plan.TotalCTAs,
		plan.ComputeCTAs, plan.DispatchCTAs, plan.CombineCTAs, plan.TBOSpeedup > 1.0)
	// Output: arch=sm_107f gpus=144 ctas=224 (141+41+42) speedup>1=true
}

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
