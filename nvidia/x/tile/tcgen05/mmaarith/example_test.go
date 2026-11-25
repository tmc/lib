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

func ExampleMXF4Dot() {
	a := [32]byte{0x02} // E2M1 1 followed by 0
	unit := [2]byte{127, 127}
	fmt.Printf("%08x\n", mmaarith.MXF4Dot(&a, &a, unit, unit, 0))
	// Output: 3f800000
}

func ExampleBF16GEMMSchedule() {
	a := make([]uint16, 16)
	a[0] = 0x3f80
	fmt.Printf("%08x\n", mmaarith.BF16GEMMSchedule(a, a, 1, 1, 16, 1)[0])
	// Output: 3f800000
}

func ExampleBF16GEMMScheduleBK() {
	a := make([]uint16, 64)
	a[0], a[32] = 0x3f80, 0x3f80
	fmt.Printf("%08x\n", mmaarith.BF16GEMMScheduleBK(a, a, 1, 1, 64, 32, 2)[0])
	// Output: 40000000
}

func ExampleMXF8GEMMSchedule() {
	a := make([]byte, 32)
	a[0] = 0x38
	unit := []byte{127}
	fmt.Printf("%08x\n", mmaarith.MXF8GEMMSchedule(a, a, unit, unit, 1, 1, 32, 1)[0])
	// Output: 3f800000
}

func ExampleMXF8GEMMScheduleBK() {
	a := make([]byte, 128)
	a[0], a[64] = 0x38, 0x38
	unit := []byte{127, 127, 127, 127}
	fmt.Printf("%08x\n", mmaarith.MXF8GEMMScheduleBK(a, a, unit, unit, 1, 1, 128, 64, 2)[0])
	// Output: 40000000
}
