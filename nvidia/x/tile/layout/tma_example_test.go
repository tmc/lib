package layout_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func Example_tma() {
	m, _ := layout.NewMulticast(0, []uint32{1, 2}, 128)
	fmt.Println(m.Mask, m.CompleteAll())
	// Output: 6 false
}
