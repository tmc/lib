package tileiras_test

import (
	"errors"
	"fmt"
	"log"
	"os"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/tileiras"
)

func ExampleParseRemarksYAML() {
	yamlData := []byte(`--- !Failure
Pass:            Memory
Name:            RemarkMemoryTmaLoadFailed
DebugLoc:        { File: 'kernel.cu', Line: 14, Column: 5 }
Function:        matrix
Args:
  - RemarkId:    5
  - Remark:      Failed to select TMA load instruction
  - Reason:      non-contiguous stride along dim 1
...
`)

	remarks, err := tileiras.ParseRemarksYAML(yamlData)
	if err != nil {
		panic(err)
	}

	for _, rmk := range remarks {
		if rmk.IsTMAFailure() {
			fmt.Printf("TMA Bottleneck at line %d: %s (Reason: %s)\n", rmk.Line, rmk.Remark, rmk.Reason)
		}
	}

	// Output:
	// TMA Bottleneck at line 14: Failed to select TMA load instruction (Reason: non-contiguous stride along dim 1)
}

// ExampleLoad needs a GPU and a driver with a Tile IR compiler, so it
// is compiled but not run.
func ExampleLoad() {
	dev, err := cuda.NewDevice(0)
	if err != nil {
		log.Fatal(err)
	}
	defer dev.Close()
	bytecode, err := os.ReadFile("rmsnorm_2048.tilebc")
	if err != nil {
		log.Fatal(err)
	}
	res, err := tileiras.Load(dev, bytecode)
	if errors.Is(err, tileiras.ErrDriverCannotJITTileIR) {
		fmt.Printf("driver %d cannot JIT Tile IR; assemble with tileiras instead\n", res.DriverVersion)
		return
	}
	if err != nil {
		log.Fatalf("%v\n%s", err, res.ErrorLog)
	}
	fmt.Printf("loaded with driver %d\n", res.DriverVersion)
}
