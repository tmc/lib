package cargalignfix

import "github.com/tmc/lib/nvidia/x/cuda/kernel"

var packed = kernel.Schema{
	Params: []kernel.Param{
		{Name: "n", Type: "u32", Offset: 0},
		{Name: "p", Type: "ptr", IsPointer: true, Offset: 4}, // want `parameter p declares offset 4; cudakernel.Schema places it at offset 8`
		{Name: "q", Type: "ptr", IsPointer: true},            // want `parameter q declares offset 0; cudakernel.Schema places it at offset 16`
	},
	TotalParamBytes: 12, // want `layout declares 12 total parameter bytes; cudakernel.Schema computes 24`
}

var declared, _ = kernel.NewSchema(
	kernel.Param{Name: "a", Type: "u32", Offset: 0},
	kernel.Param{Name: "b", Type: "u64", Offset: 4}, // want `parameter b declares offset 4; cudakernel.Schema places it at offset 8`
)

//cuda:kernelparams
type Tail struct { // want `kernel parameter block Tail is 12 bytes in Go; cudakernel.Schema computes 16 total parameter bytes`
	a uint32
	b uint32
	c uint32
}
