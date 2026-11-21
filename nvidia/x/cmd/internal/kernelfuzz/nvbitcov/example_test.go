// SPDX-License-Identifier: Apache-2.0

package nvbitcov_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/nvbitcov"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func ExampleBlockID() {
	id0 := nvbitcov.BlockID("branch_kernel", 0)
	id1 := nvbitcov.BlockID("branch_kernel", 1)
	_, next := sass.EdgeIndex(0, id0)
	idx01, _ := sass.EdgeIndex(next, id1)
	_, next = sass.EdgeIndex(0, id1)
	idx10, _ := sass.EdgeIndex(next, id0)
	fmt.Printf("distinct=%v in_upper_half=%v\n", idx01 != idx10, idx01 >= nvbitcov.MapSize/2 && idx10 >= nvbitcov.MapSize/2)
	// Output:
	// distinct=true in_upper_half=true
}

func ExampleParse() {
	const raw = `NVBITCOV 1
KERNEL 0 2 0 3 branch_kernel
BB 0 0 0x0 101 5 4
BB 0 1 0x50 102 3 2
BB 0 2 0x80 103 4 0
EDGE 32869 4
EDGE 32819 2
END
`
	m, err := nvbitcov.Parse(strings.NewReader(raw))
	if err != nil {
		panic(err)
	}
	if err := m.CheckLiveness(); err != nil {
		panic(err)
	}
	k := m.Kernel("branch_kernel")
	fmt.Printf("kernel=%s launches=%d bbs=%d/%d edges=%d bitmap=%v\n",
		k.Name, k.Launches, k.CoveredBlocks(), k.TotalBlocks(), m.CoveredEdges(), k.BlockBitmap())
	// Output:
	// kernel=branch_kernel launches=2 bbs=2/3 edges=2 bitmap=[3 2 0]
}
