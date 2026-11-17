package cuda_test

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func ExampleErrUnsupported() {
	err := fmt.Errorf("cudacluster: no feature record for sm_98a: %w", cuda.ErrHardwarePending)
	switch {
	case errors.Is(err, cuda.ErrUnsupported):
		fmt.Println("refused")
	case errors.Is(err, cuda.ErrHardwarePending):
		fmt.Println("not yet measured")
	}
	// Output: not yet measured
}
