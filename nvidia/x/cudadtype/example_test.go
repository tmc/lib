package cudadtype_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudadtype"
)

func Example() {
	d, err := cudadtype.Parse("bf16")
	if err != nil {
		panic(err)
	}
	fmt.Println(d, d.Bits(), d.CType(), d.Round(1.00390625))
	fmt.Println(cudadtype.E2M1, cudadtype.E2M1.Bits())
	// Output:
	// bf16 16 uint16_t 1
	// e2m1 4
}
