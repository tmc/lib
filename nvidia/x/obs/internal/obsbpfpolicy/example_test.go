package obsbpfpolicy_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsbpfpolicy"
)

func Example() {
	r := obsbpfpolicy.Reorder{Destination: obsbpfpolicy.DestinationUnused, Position: obsbpfpolicy.PositionTail}
	fmt.Println(r.Valid())
	fmt.Println(r)
	// Output:
	// <nil>
	// unused/tail
}

func ExamplePolicyBudget() {
	b := obsbpfpolicy.NewBudget(2)
	fmt.Println(b.Step(2))
	fmt.Println(b.Used())
	// Output:
	// <nil>
	// 2
}
