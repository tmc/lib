package cudaoccupancy_test

import (
	"log"
	"os"

	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
)

// ExampleBuildHierarchy joins a kernel's compiled resources, its launch and
// the counters of one run into a record of each memory level it uses. A
// value nothing supplied is printed as unavailable, with the reason below.
func ExampleBuildHierarchy() {
	h, err := cudaoccupancy.BuildHierarchy(cudaoccupancy.HierarchyInput{
		Name:   "matvec",
		Arch:   "sm_121",
		Kernel: &cudaoccupancy.KernelResource{Name: "matvec", Registers: 40, StaticSharedMem: 1024},
		Launch: &cudaoccupancy.Launch{Threads: 256, Source: "example"},
		Counters: map[string]float64{
			"lts__t_sectors.sum":                         1 << 16,
			"lts__t_sector_hit_rate.pct":                 75,
			"lts__t_sectors_srcunit_tex_lookup_miss.sum": 1 << 14,
			"gpu__time_duration.sum":                     8000,
		},
	})
	if err != nil {
		log.Fatal(err)
	}
	if err := h.WriteText(os.Stdout); err != nil {
		log.Fatal(err)
	}
	// Output:
	// kernel matvec on sm_121
	// LEVEL          CAPACITY                  DECLARED                    MOVED
	// Register       65536 registers (probed)  10240 registers (compiled)  unavailable [1]
	//   per_thread   40 registers (compiled)
	//   stack_frame  0 bytes (compiled)
	// Shared         102400 bytes (probed)  1024 bytes (planned)  unavailable [2]
	//   static       1024 bytes (compiled)
	//   dynamic      0 bytes (planned)
	// TensorMemory   0 columns (table)        unavailable [3]  unavailable [4]
	// L2             25165824 bytes (probed)  unavailable [5]  2097152 bytes (measured)
	//   hit_rate     75 percent (measured)
	// DRAM           unavailable [6]  unavailable [7]  524288 bytes (measured)
	//   ceiling      273 GB/s (table)
	//   ceiling_pct  24.01 percent (table)
	// [1] Register moved: no counter reports register-file traffic
	// [2] Shared moved: no shared-memory traffic counter is read
	// [3] TensorMemory declared: no SASS or tensor-memory allocation supplied
	// [4] TensorMemory moved: the device has no tensor memory
	// [5] L2 declared: a kernel declares no L2 storage
	// [6] DRAM capacity: cudadevicetable records no device-memory size
	// [7] DRAM declared: a kernel declares no device-memory storage
}
