package clusterdim

import (
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

//cuda:ptx entry.ptx kernel
func mismatch(f driver.Function) {
	cuda.RawKernel(f).WithClusterDim(driver.Dims(4, 1, 1)).Launch() // want "launch cluster dimensions .+ differ from linked PTX requirement .+"
}

//cuda:ptx entry.ptx kernel
func match(f driver.Function) {
	cuda.RawKernel(f).WithClusterDim(driver.Dims(2, 1, 1)).Launch()
}

//cuda:ptx entry.ptx kernel
func inherent(f driver.Function) {
	cuda.RawKernel(f).Launch()
}
