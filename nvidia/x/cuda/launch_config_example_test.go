package cuda_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/shape"
)

func ExampleConfig() {
	config := cuda.Config{Grid: shape.Grid3D{X: 8, Y: 1, Z: 1}, Block: driver.Dims(32, 1, 1), SharedMem: 1024}
	fmt.Println(config.Grid, config.SharedMem)
	// Output: (8, 1, 1) 1024
}

func ExampleLauncher_Config() {
	launcher := cuda.RawKernel(0).Config(cuda.Config{Grid: shape.Grid3D{X: 8, Y: 1, Z: 1}, Block: driver.Dims(32, 1, 1)})
	fmt.Println(launcher != nil)
	// Output: true
}
