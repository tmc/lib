package launchcensus_test

import (
	"fmt"

	"github.com/tmc/lib/examples/internal/launchcensus"
)

func Example() {
	serveCU := launchcensus.ModuleIDOf([]byte("serve.cu image"))
	gen := launchcensus.ModuleIDOf([]byte("egraph image"))
	var r launchcensus.Registry
	r.Register(serveCU, launchcensus.Handwritten, "serve.cu")
	r.Register(gen, launchcensus.Generated, "egraph")

	rep, _ := r.Census([]launchcensus.Launch{
		{Kernel: "ServeAttention", Module: gen, Count: 15},
		{Kernel: "ServeAttention", Module: serveCU, Count: 1},
	})
	fmt.Println(rep.Total, rep.ByOrigin[launchcensus.Generated], rep.ByOrigin[launchcensus.Handwritten])
	for _, e := range rep.Of(launchcensus.Handwritten) {
		fmt.Println(e.Kernel, e.Module, e.Count)
	}
	// Output:
	// 16 15 1
	// ServeAttention serve.cu 1
}
