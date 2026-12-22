package sancheck

import _ "embed"

// PlantedSource is the embedded CUDA source of the planted fault kernels used
// to verify that every sanitizer tool and the fuzzed legal-shape gate fire on
// their target bug classes.
//
//go:embed testdata/planted/planted.cu
var PlantedSource string

// PlantedCase pairs one planted kernel with the tool(s) that must catch it.
type PlantedCase struct {
	Kernel      string
	Description string
	Tools       []Tool
}

// PlantedCases returns the positive-control planted kernels in gate order.
func PlantedCases() []PlantedCase {
	return []PlantedCase{
		{
			Kernel:      "plant_global_oob",
			Description: "off-by-one global read",
			Tools:       []Tool{ToolMemcheck, ToolSanpatch},
		},
		{
			Kernel:      "plant_missing_syncthreads",
			Description: "missing __syncthreads before cross-warp shared read",
			Tools:       []Tool{ToolRacecheck},
		},
		{
			Kernel:      "plant_shared_ww_race",
			Description: "shared write-write race across warps",
			Tools:       []Tool{ToolRacecheck},
		},
		{
			Kernel:      "plant_uninit_shared",
			Description: "uninitialized shared and global scratch read",
			Tools:       []Tool{ToolInitcheck},
		},
		{
			Kernel:      "plant_barrier_diverge",
			Description: "divergent __syncthreads inside partial-warp branch",
			Tools:       []Tool{ToolSynccheck, ToolSanpatch},
		},
		{
			Kernel:      "plant_untested_shape_oob",
			Description: "OOB read/write reached only at untested legal non-multiple shapes",
			Tools:       []Tool{ToolMemcheck, ToolSanpatch},
		},
	}
}
