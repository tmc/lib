package nvjitlink_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/nvjitlink"
)

func ExampleCompilePTX() {
	_, _, err := nvjitlink.CompilePTX(nil, "sm_89")
	fmt.Println(err)
	// Output: nvjitlink: empty ptx
}
