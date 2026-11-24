package vmmarena_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/vmmarena"
)

type exampleProber struct{}

func (exampleProber) AddressRange(ptr driver.DevicePtr) (driver.DevicePtr, uint64, error) {
	if ptr < 0x2000 {
		return 0x1000, 0x1000, nil
	}
	return 0x2000, 0x1000, nil
}

func ExampleDiscoverAllocations() {
	allocs, err := vmmarena.DiscoverAllocations(exampleProber{}, []vmmarena.Range{
		{Name: "w0", Base: 0x1000, Size: 0x400},
		{Name: "w1", Base: 0x1800, Size: 0x200},
		{Name: "w2", Base: 0x2000, Size: 0x400},
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	for _, a := range allocs {
		fmt.Printf("0x%x +%d\n", uint64(a.Base), a.Size)
	}
	// Output:
	// 0x1000 +4096
	// 0x2000 +4096
}

func ExampleCoalesceRegions() {
	merged, ok := vmmarena.CoalesceRegions(
		[]vmmarena.Range{
			{Base: 0x1000, Size: 0x200},
			{Base: 0x1400, Size: 0x200},
		},
		[]vmmarena.SegmentBlock{
			{SegmentBase: 0x1000, Base: 0x1000, Size: 0x400},
			{SegmentBase: 0x1000, Base: 0x1400, Size: 0x400},
		},
	)
	fmt.Printf("coalesced=%v count=%d size=%d\n", ok, len(merged), merged[0].Size)
	// Output:
	// coalesced=true count=1 size=2048
}
