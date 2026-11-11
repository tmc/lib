package cudadevicetable_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
)

func ExampleGuard() {
	g, err := cudadevicetable.Guard("tcgen05")
	if err != nil {
		panic(err)
	}
	fmt.Printf("#if %s\n// tcgen05 path\n#endif\n", g)
	// Output:
	// #if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM107_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL))
	// // tcgen05 path
	// #endif
}
