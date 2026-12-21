package cubincheck_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/cubincheck"
	"github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func Example() {
	bindings := []cubincheck.Binding{{Symbol: "copy", ParamSizes: []int{8, 8, 4}}}
	coverage, err := cubincheck.Check(nil, 9, 0, bindings)
	fmt.Println(err != nil, coverage["abi"].Unavailable)
	// Output: true 1
}

func ExampleCheck() {
	bindings := []cubincheck.Binding{{Symbol: "copy"}, {Symbol: "scale"}}
	coverage, err := cubincheck.Check([]byte("truncated"), 9, 0, bindings)
	fmt.Println(err != nil, coverage["target"].Requested, coverage["target"].Checked)
	// Output: true 2 0
}

func ExampleDecode() {
	_, _, err := cubincheck.Decode(nil, "copy")
	fmt.Println(err != nil)
	// Output: true
}

func ExampleSharedLimit() {
	k := elf.Kernel{SharedBytes: 3088}
	limit, ok := cubincheck.SharedLimit(k, 90, 512, sass.DeviceProperties{}, [3]int{128, 1, 1})
	fmt.Println(ok, limit.Bytes, limit.MaxBytes, limit.BlockX)
	// Output: true 3600 4608 128
}

func ExampleValidateBlockBounds() {
	bb := cubincheck.ValidateBlockBounds(elf.Kernel{}, [3]int{16, 8, 4})
	fmt.Println(bb.BlockX, bb.MaxBlockY, bb.MaxBlockZ)
	// Output: 16 8 4
}
