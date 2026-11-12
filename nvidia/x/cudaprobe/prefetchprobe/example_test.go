package prefetchprobe_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaprobe/prefetchprobe"
)

// An arm is compared with its control, and with how far a repeat of the
// control lands from it.
func ExampleCompare() {
	const jsonl = `
{"probe":"P6d","arm":"d.cold","sample":0,"ns":12000}
{"probe":"P6d","arm":"d.cold-null","null":true,"sample":0,"ns":12100}
{"probe":"P6d","arm":"d.warm","sample":0,"ns":2800}
{"probe":"P6d","arm":"d.cold","sample":1,"ns":12200}
{"probe":"P6d","arm":"d.cold-null","null":true,"sample":1,"ns":12000}
{"probe":"P6d","arm":"d.warm","sample":1,"ns":2700}
`
	samples, err := prefetchprobe.ReadSamples(strings.NewReader(jsonl))
	if err != nil {
		fmt.Println(err)
		return
	}
	arms, err := prefetchprobe.Plan(24<<20, 48)
	if err != nil {
		fmt.Println(err)
		return
	}
	res, err := prefetchprobe.Compare(samples, arms)
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, r := range res[1:] {
		fmt.Printf("%s: %.0f ns, %.2f of %s, null spread %.2f, resolved %v\n", r.Arm, r.Median, r.Ratio, r.Control, r.NullSpread, r.Resolved)
	}
	// Output:
	// d.cold-null: 12050 ns, 1.00 of d.cold, null spread 0.01, resolved false
	// d.warm: 2750 ns, 0.23 of d.cold, null spread 0.01, resolved true
}

// The plan's first arm reads the smallest region cold: a stream of 8
// times L2, then one operation on a sixteenth of L2.
func ExamplePlan() {
	arms, err := prefetchprobe.Plan(24<<20, 48)
	if err != nil {
		fmt.Println(err)
		return
	}
	a := arms[0]
	fmt.Println(a.Name)
	for _, st := range a.Steps {
		fmt.Printf("read %d tiles per block of %s\n", st.Op.B.Tiles, st.Op.B.Buf)
	}
	// Output:
	// a.cold/1.5MiB
	// read 128 tiles per block of D
	// read 1 tiles per block of W
}
