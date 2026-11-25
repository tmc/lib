package mmaarith_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/tile/tcgen05/mmaarith"
)

func Example() {
	a := [16]uint16{0x3f80} // BF16 1
	b := [16]uint16{0x4000} // BF16 2
	fmt.Printf("%08x\n", mmaarith.BF16Dot(&a, &b, 0))
	// Output: 40000000
}

func ExampleBF16Dot() {
	a := [16]uint16{0x3f80}
	fmt.Printf("%08x\n", mmaarith.BF16Dot(&a, &a, 0x3f800000))
	// Output: 40000000
}

func ExampleF16Dot() {
	a := [16]uint16{0x3c00} // FP16 1
	fmt.Printf("%08x\n", mmaarith.F16Dot(&a, &a, 0))
	// Output: 3f800000
}

func ExampleMXF8Dot() {
	a := [32]byte{0x38} // E4M3 1
	fmt.Printf("%08x\n", mmaarith.MXF8Dot(&a, &a, 127, 127, 0))
	// Output: 3f800000
}
