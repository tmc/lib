package telemetry_test

import (
	"context"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func ExampleNewNVMLFabricReader() {
	_, err := telemetry.NewNVMLFabricReader(0, nil, telemetry.RealClock{}, "node", "epoch", telemetry.MIGScopeUnknown, 1000000000)
	fmt.Println(err)
	// Output: fabric reader requires a device
}

func ExampleNVMLFabricReader_Read() {
	var reader telemetry.NVMLFabricReader
	_, err := reader.Read(context.Background())
	fmt.Println(err)
	// Output: invalid fabric reader
}
