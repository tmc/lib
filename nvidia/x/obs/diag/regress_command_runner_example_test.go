package diag_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

func ExampleOutputDigest() {
	digest, err := diag.OutputDigest([]float64{1, 2.5})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(len(digest))
	// Output:
	// 64
}
