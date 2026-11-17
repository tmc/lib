package nvl72_test

import (
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/nvl72"
	"os"
	"strings"
)

func Example_imex() {
	f, err := os.Open("testdata/dcgm-spec-580.30.json")
	if err != nil {
		panic(err)
	}
	defer f.Close()
	snapshot, err := nvl72.ReadIMEX(f, nvl72.DCGMSpec58030, nvl72.Limits{})
	if err != nil {
		panic(err)
	}
	fmt.Println(snapshot.Status, len(snapshot.Nodes))
	// Output: DEGRADED 2
}
func ExampleReadIMEX() {
	f, err := os.Open("testdata/dcgm-spec-580.30.json")
	if err != nil {
		panic(err)
	}
	defer f.Close()
	s, err := nvl72.ReadIMEX(f, nvl72.DCGMSpec58030, nvl72.Limits{Nodes: 8})
	if err != nil {
		panic(err)
	}
	fmt.Println(s.Nodes["3"].Connections["6"].Status)
	_, listed := s.Nodes["6"]
	fmt.Println(listed)
	// Output:
	// CONNECTED
	// false
}
func ExampleProfile() {
	fmt.Println(nvl72.DCGMSpec58030) // Output: dcgm-64df9f89-spec-580.30
}
func ExampleLimits() {
	fmt.Println(nvl72.Limits{Nodes: 8}.Nodes) // Output: 8
}
func ExampleSnapshot() {
	s := nvl72.Snapshot{Status: "DEGRADED"}
	fmt.Println(s.Status) // Output: DEGRADED
}
func ExampleNode() {
	n := nvl72.Node{}
	fmt.Println(n.Version == nil, n.Hostname == nil) // Output: true true
}
func ExampleConnection() {
	c := nvl72.Connection{Status: "CONNECTED", Changed: true}
	fmt.Println(c.Status, c.Changed) // Output: CONNECTED true
}

func ExampleUnsupportedProfileError() {
	_, err := nvl72.ReadIMEX(strings.NewReader(`{}`), nvl72.Profile("unknown"), nvl72.Limits{})
	var unsupported *nvl72.UnsupportedProfileError
	fmt.Println(errors.As(err, &unsupported), unsupported.Profile)
	// Output: true unknown
}
