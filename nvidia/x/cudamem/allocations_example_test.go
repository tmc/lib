package cudamem_test

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudamem"
)

// A start that refuses a plan before allocating can show it allocated
// nothing by comparing Allocations across the refusal.
func ExampleAllocations() {
	before := cudamem.Allocations()
	err := func() error {
		if need, have := 30<<30, 24<<30; need > have {
			return errors.New("plan does not fit")
		}
		return nil // allocate here
	}()
	fmt.Println(err, cudamem.Allocations()-before)
	// Output: plan does not fit 0
}
