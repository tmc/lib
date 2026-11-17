package nvl72_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/nvl72"
	"strings"
)

// ExampleIMEXLinkIssues lists the connections that keep a three-node IMEX
// domain from being ready: nodes 0 and 2 report no connection to node 1,
// and node 0's connection to node 2 is down.
func ExampleIMEXLinkIssues() {
	const snapshot = `{"nodes":{
		"0":{"status":"READY","changed":false,"host":"a","connections":{"2":{"host":"c","status":"DISCONNECTED","changed":false}}},
		"1":{"status":"READY","changed":false,"host":"b","connections":{"0":{"host":"a","status":"CONNECTED","changed":false},"2":{"host":"c","status":"CONNECTED","changed":false}}},
		"2":{"status":"READY","changed":false,"host":"c","connections":{"0":{"host":"a","status":"CONNECTED","changed":false}}}},
		"timestamp":"5/22/2025 19:46:40.891","status":"UP"}`
	snap, err := nvl72.ReadIMEX(strings.NewReader(snapshot), nvl72.DCGMSpec58030, nvl72.Limits{})
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, l := range nvl72.IMEXLinkIssues(&snap) {
		fmt.Printf("%s->%s %s\n", l.FromNode, l.ToNode, l.Status)
	}
	// Output:
	// 0->1 MISSING
	// 0->2 DISCONNECTED
	// 2->1 MISSING
}
