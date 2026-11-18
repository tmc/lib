package cudapmpred_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudapmpred"
)

func Example() {
	// Start with a basic NOP instruction on sm_121a.
	nop := sass.Encoding{
		Lo: 0x0000000000007918,
		Hi: 0x000e220000000000,
	}

	// Tag the instruction with PM1 for per-instruction hardware event counting.
	tagged, err := cudapmpred.EncodePMPred(nop, cudapmpred.PM1, sass.SM121a)
	if err != nil {
		panic(err)
	}

	pred, err := cudapmpred.DecodePMPred(tagged, sass.SM121a)
	if err != nil {
		panic(err)
	}

	fmt.Println("pm_pred:", pred)
	// Output:
	// pm_pred: PM1
}

func ExampleParsePMPred() {
	p1, _ := cudapmpred.ParsePMPred("PM1")
	p2, _ := cudapmpred.ParsePMPred("2")
	pNone, _ := cudapmpred.ParsePMPred("NONE")

	fmt.Println(p1, p2, pNone)
	// Output:
	// PM1 PM2 PMN
}
