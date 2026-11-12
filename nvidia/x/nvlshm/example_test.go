//go:build !windows

package nvlshm_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/imex"
	"github.com/tmc/lib/nvidia/x/nvlshm"
)

// Example rounds an allocation up to the driver's VMM granularity. Symmetric
// allocations must be a whole number of granules on every rank.
func Example() {
	n, err := nvlshm.PadTo(3<<20, 2<<20)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(n)
	// Output: 4194304
}

// ExampleGranularity reports the device's minimum VMM allocation granularity.
// It reports the error and returns when no CUDA device is present.
func ExampleGranularity() {
	gran, err := nvlshm.Granularity(0)
	if err != nil {
		fmt.Println("granularity:", err)
		return
	}
	fmt.Println(gran > 0)
}

// ExampleIMEXLinkIssues lists the connections that keep a three-node IMEX
// domain from being ready: nodes 0 and 2 report no connection to node 1,
// and node 0's connection to node 2 is down.
func ExampleIMEXLinkIssues() {
	const snapshot = `{"nodes":{
		"0":{"status":"READY","changed":false,"host":"a","connections":{"2":{"host":"c","status":"DISCONNECTED","changed":false}}},
		"1":{"status":"READY","changed":false,"host":"b","connections":{"0":{"host":"a","status":"CONNECTED","changed":false},"2":{"host":"c","status":"CONNECTED","changed":false}}},
		"2":{"status":"READY","changed":false,"host":"c","connections":{"0":{"host":"a","status":"CONNECTED","changed":false}}}},
		"timestamp":"5/22/2025 19:46:40.891","status":"UP"}`
	snap, err := imex.Read(strings.NewReader(snapshot), imex.DCGMSpec58030, imex.Limits{})
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, l := range nvlshm.IMEXLinkIssues(&snap) {
		fmt.Printf("%s->%s %s\n", l.FromNode, l.ToNode, l.Status)
	}
	// Output:
	// 0->1 MISSING
	// 0->2 DISCONNECTED
	// 2->1 MISSING
}
