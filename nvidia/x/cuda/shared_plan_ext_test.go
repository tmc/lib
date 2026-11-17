package cuda_test

import (
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/shape"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func TestCheckSharedPlanTypedNil(t *testing.T) {
	var typedNil *layout.Plan
	if _, err := cuda.CheckSharedPlan(nil, typedNil, 0); err == nil {
		t.Fatal("typed-nil *cudashared.Plan accepted")
	}
	if _, err := cuda.PrepareSharedPlan(nil, typedNil, 0); err == nil {
		t.Fatal("typed-nil *cudashared.Plan accepted by PrepareSharedPlan")
	}
}

func ExampleConfig_AutoGrid() {
	tensorShape, err := shape.New(512, 512)
	if err != nil {
		panic(err)
	}
	tileShape, err := shape.New(32, 32)
	if err != nil {
		panic(err)
	}
	part, err := layout.NewPartition(driver.DevicePtr(0x1000), tensorShape, tileShape, 4)
	if err != nil {
		panic(err)
	}

	var cfg cuda.Config
	if err := cfg.AutoGrid(part); err != nil {
		panic(err)
	}
	fmt.Printf("grid: %s\n", cfg.Grid)
	// Output:
	// grid: (16, 16, 1)
}
