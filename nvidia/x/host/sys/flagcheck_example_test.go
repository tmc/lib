package sys_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/sys"
)

func ExampleParseGoTest() {
	// A test flag before the package list is a mistake go test reports
	// only on the GPU host, as a missing package.
	_, probs := sys.ParseGoTest(strings.Fields("-count=1 -update-census ./x/cudasass"))
	for _, p := range probs {
		fmt.Println(p)
	}
	g, _ := sys.ParseGoTest(strings.Fields("-count=1 ./x/cudasass -update-census -args -v"))
	fmt.Printf("packages %q, to the binary %q, after -args %q\n", g.Packages, g.Binary, g.Args)
	// Output:
	// -update-census: unknown to go test before the package list, where go test cannot parse it; move it after the packages or after -args
	// packages ["./x/cudasass"], to the binary ["-update-census"], after -args ["-v"]
}

func ExampleCheckArgs() {
	s := sys.Set{"json": true, "out": false}
	fmt.Println(sys.CheckArgs(s, []string{"-json", "-out", "facts.json", "-compile=false"}))
	// Output:
	// [-compile=false: flag provided but not defined]
}
