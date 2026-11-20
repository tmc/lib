package launchsmem

import (
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func wrong(f driver.Function) {
	cuda.RawKernel(f).Launch() // want "launch requests 0 bytes of dynamic shared memory, but recorded kernel k declares 32"
}

func right(f driver.Function) {
	cuda.RawKernel(f).SharedMem(32).Launch()
}
