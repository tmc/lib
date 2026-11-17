package cudatest_test

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

// A probe reporting no defects has either found none or not run. Assert
// refuses to call that clean without controls that say which.
func ExamplePlanted() {
	err := cudatest.Assert(
		cudatest.Planted{Site: "score_tile", Reported: 1, Ran: true},
		cudatest.Adjacent{Site: "score_tile+1", Reported: 0, Ran: true},
		cudatest.Counted{Site: "score_tile", Want: 2, Got: 2,
			Why: "warm-up launch: one read, one write", Ran: true},
		cudatest.Refused{Site: "sm_90 object", Rejected: true, Ran: true},
		cudatest.Undisturbed{Site: "logits", ObserverOff: "d0", ObserverOn: "d0", Ran: true},
	)
	fmt.Println(err)
	// Output: <nil>
}

// A clean report with no control is the failure this package exists to catch.
func ExampleAssert() {
	fmt.Println(cudatest.Assert())
	// Output: cudaliveness: no controls: a clean report with no control is not a measurement
}

// A control nobody ran is the absence of a measurement, not a negative one.
func ExampleAssert_unrun() {
	err := cudatest.Assert(cudatest.Planted{Site: "score_tile"})
	fmt.Println(errors.Is(err, cuda.ErrHardwarePending), errors.Is(err, cudatest.ErrNotLive))
	// Output: true false
}

// A count is evidence only with its derivation. Matching numbers nobody can
// account for are refused.
func ExampleCounted() {
	unexplained := cudatest.Counted{Site: "score_tile", Want: 2, Got: 2, Ran: true}
	fmt.Println(unexplained.Check())
	// Output: instrumentation count at score_tile: want 2: cudaliveness: expected count has no derivation
}
