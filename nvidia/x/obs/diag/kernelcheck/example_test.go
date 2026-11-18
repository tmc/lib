package kernelcheck_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

func Example() {
	lp := kernelcheck.DefaultLaunchParams()
	lc := lp.LaunchContract()
	dims, err := lc.Grid.GridDims(1024)
	if err != nil {
		panic(err)
	}
	a, b := kernelcheck.GenerateVectorAddInputs(4, 1)
	fmt.Println(dims, lc.Block, a[0]+b[0])
	// Output:
	// [2 1 1] [128 1 1] -1.25
}

func ExampleCheckStaticFiles() {
	const cubinPath = "../../../isa/sass/testdata/roundtrip/sm121a-roundtrip.cubin.hex"
	lp := kernelcheck.DefaultLaunchParams()
	_, res, err := kernelcheck.CheckStaticFiles(cubinPath, "", "addk", lp.LaunchContract())
	if err != nil {
		panic(err)
	}
	fmt.Println(res.Kernel, res.Target, res.Facts.EncodingsVerified, res.Facts.ContractComplete, res.Facts.LaunchOK)
	// Output:
	// addk sm_121a true true true
}
