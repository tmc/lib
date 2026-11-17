package graph_test

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

func ExampleGenerateReductionFixtureWithCapability() {
	// Recorded launch limits, not a native execution result.
	warp, _ := graph.NewGroup(graph.Warp, driver.Dim3{X: 32, Y: 1, Z: 1})
	record, _ := devicetable.Lookup("sm_121")
	f, err := graph.GenerateReductionFixtureWithCapability(warp, "sm_121a", record)
	fmt.Println(f.Target, f.Launch.Block, err)
	// Output: sm_121a 32x1x1 <nil>
}

func ExampleFixture_ValidateCapability() {
	warp, _ := graph.NewGroup(graph.Warp, driver.Dim3{X: 32, Y: 1, Z: 1})
	f, _ := graph.GenerateReductionFixtureForTarget(warp, "sm_121a")
	record, _ := devicetable.Lookup("sm_121a") // Same device limits as sm_121.
	fmt.Println(f.ValidateCapability(record))
	err := f.ValidateCapability(devicetable.Architecture{})
	fmt.Println(errors.Is(err, graph.ErrCapabilityAbsent), errors.Is(err, graph.ErrCapabilityUnsupported))
	// Output:
	// <nil>
	// true false
}
