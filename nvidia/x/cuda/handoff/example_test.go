package handoff_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda/handoff"
)

func Example() {
	u, err := handoff.New(handoff.Options{RunID: "example-run"})
	if err != nil {
		panic(err)
	}
	defer u.Close()

	ln, err := u.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		panic(err)
	}
	defer ln.Close()

	if err := u.Ready(); err != nil {
		panic(err)
	}
	fmt.Printf("child=%v gen=%d run=%s\n", u.IsChild(), u.GenerationID(), u.RunID())
	// Output:
	// child=false gen=0 run=example-run
}

func ExampleSlabMode() {
	fmt.Println(handoff.RequireSameVA, handoff.AllowRelocate)
	// Output:
	// require_same_va allow_relocate
}

func ExampleSlabAccess() {
	fmt.Println(handoff.AccessReadOnly, handoff.AccessReadWrite)
	// Output:
	// read_only read_write
}
