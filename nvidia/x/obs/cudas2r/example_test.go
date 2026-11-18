package cudas2r_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudas2r"
)

func Example() {
	// Look up SR_TID.X in the 256-entry special register table.
	desc, ok := cudas2r.LookupByName("SR_TID.X")
	if !ok {
		panic("SR_TID.X not found")
	}

	fmt.Printf("%s: index=%d ptx=%s read-only=%v\n", desc.Name, desc.Index, desc.PTXName, desc.ReadOnly)
	// Output:
	// SR_TID.X: index=33 ptx=%tid.x read-only=true
}

func ExampleEncodeS2R() {
	ctrl := sass.ControlCode{Stall: 2, Yield: true, WriteBarrier: 7, ReadBarrier: 7}
	// Encode S2R R0, SR_LANEID (index 0).
	enc, err := cudas2r.EncodeS2R(0, 0, "", ctrl)
	if err != nil {
		panic(err)
	}

	fmt.Printf("Lo=%#016x selector=%d\n", enc.Lo, (enc.Hi>>8)&0xff)
	// Output:
	// Lo=0x0000000000007919 selector=0
}
