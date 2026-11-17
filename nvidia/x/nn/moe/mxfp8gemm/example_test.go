package mxfp8gemm_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/nn/moe/mxfp8gemm"
)

func ExampleReference() {
	// Two groups: rows 0-1 of x use weight row 0, row 2 uses weight row 1.
	x := mxfp8gemm.Matrix{Rows: 3, Cols: 32, Data: make([]byte, 3*32), Scales: []byte{127, 127, 128}}
	w := mxfp8gemm.Matrix{Rows: 2, Cols: 32, Data: make([]byte, 2*32), Scales: []byte{127, 126}}
	for i := range 32 {
		x.Data[i], x.Data[32+i], x.Data[64+i] = 0x38, 0x40, 0x38 // 1, 2, 1
		w.Data[i], w.Data[32+i] = 0x38, 0x48                     // 1, 4
	}
	res, err := mxfp8gemm.Reference(x, w, []int32{0, 2, 3})
	if err != nil {
		panic(err)
	}
	fmt.Println(res.Value)
	// Output: [32 64 128]
}
