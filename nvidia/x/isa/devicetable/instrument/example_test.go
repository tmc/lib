package instrument_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/devicetable/instrument"
)

func ExampleLookup() {
	m, _ := instrument.Lookup("devicetable.Profile.L2Bytes")
	fmt.Println(m.Scope, m.Kind, m.Package, m.Symbol)
	// Output: one GPU reading x/cmd/cudabin/internal/devicetablecmd probes
}
