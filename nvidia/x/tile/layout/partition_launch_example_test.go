package layout_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/host/shape"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func ExampleInferLaunchGrid() {
	tensorShape, err := shape.New(1024, 2048)
	if err != nil {
		panic(err)
	}
	tileShape, err := shape.New(64, 128)
	if err != nil {
		panic(err)
	}
	partA, err := layout.NewPartition(driver.DevicePtr(0x1000), tensorShape, tileShape, 4)
	if err != nil {
		panic(err)
	}
	partB, err := layout.NewPartition(driver.DevicePtr(0x2000), tensorShape, tileShape, 4)
	if err != nil {
		panic(err)
	}

	grid, err := layout.InferLaunchGrid(shape.Grid3D{}, []layout.Partition{partA, partB})
	if err != nil {
		panic(err)
	}
	fmt.Printf("inferred grid: %s\n", grid)
	// Output:
	// inferred grid: (16, 16, 1)
}
