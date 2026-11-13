package cudadtype_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudadtype"
)

func Example() {
	d, err := cudadtype.Parse("bf16")
	if err != nil {
		panic(err)
	}
	fmt.Println(d, d.Bits(), d.CType(), d.Round(1.00390625))
	fmt.Println(cudadtype.E2M1, cudadtype.E2M1.Bits())
	// Output:
	// bf16 16 uint16_t 1
	// e2m1 4
}

func ExampleBF16bits() {
	fmt.Printf("%#04x %#04x\n", cudadtype.BF16bits(1), cudadtype.BF16bits(-2.5))
	fmt.Printf("%#04x\n", cudadtype.BF16bits(1+1.0/256)) // a tie rounds to even
	// Output:
	// 0x3f80 0xc020
	// 0x3f80
}

func ExampleBF16frombits() {
	fmt.Println(cudadtype.BF16frombits(0x3f80), cudadtype.BF16frombits(0xc020))
	// Output: 1 -2.5
}

func ExampleF16bits() {
	fmt.Printf("%#04x %#04x\n", cudadtype.F16bits(1), cudadtype.F16bits(65504))
	fmt.Printf("%#04x\n", cudadtype.F16bits(65520)) // rounds past the largest finite value
	// Output:
	// 0x3c00 0x7bff
	// 0x7c00
}

func ExampleF16frombits() {
	fmt.Println(cudadtype.F16frombits(0x3c00), cudadtype.F16frombits(0x0001))
	// Output: 1 5.9604645e-08
}

func ExampleE4M3bits() {
	fmt.Printf("%#02x %#02x\n", cudadtype.E4M3bits(1), cudadtype.E4M3bits(-1.5))
	fmt.Printf("%#02x\n", cudadtype.E4M3bits(1000)) // saturates to 448
	// Output:
	// 0x38 0xbc
	// 0x7e
}

func ExampleE4M3frombits() {
	fmt.Println(cudadtype.E4M3frombits(0x38), cudadtype.E4M3frombits(0x7e), cudadtype.E4M3frombits(0x7f))
	// Output: 1 448 NaN
}

func ExampleE2M1bits() {
	fmt.Printf("%#x %#x %#x\n", cudadtype.E2M1bits(1.75), cudadtype.E2M1bits(-0.75), cudadtype.E2M1bits(100))
	// Output: 0x4 0xa 0x7
}

func ExampleE2M1frombits() {
	fmt.Println(cudadtype.E2M1frombits(0x4), cudadtype.E2M1frombits(0xa), cudadtype.E2M1frombits(0x7))
	// Output: 2 -1 6
}

func ExampleDType_Round() {
	for _, d := range []cudadtype.DType{cudadtype.BF16, cudadtype.F16, cudadtype.E4M3, cudadtype.E2M1} {
		fmt.Println(d, d.Round(0.3), d.Round(5))
	}
	// Output:
	// bf16 0.30078125 5
	// f16 0.30004883 5
	// e4m3 0.3125 5
	// e2m1 0.5 4
}

func ExamplePlan() {
	plan := cudadtype.Plan{
		// HF's index_add_ in a BF16 model: each weighted expert output
		// rounded, then summed in BF16.
		"moe.routed": {Store: cudadtype.BF16, Acc: cudadtype.BF16},
	}
	s, err := plan.Site("moe.routed")
	if err != nil {
		panic(err)
	}
	acc := s.Add(256, float64(s.Round(1.0))) // 257 is not a BF16 value
	fmt.Println(acc, s.Round(float32(acc)))
	_, err = plan.Site("moe.shared")
	fmt.Println(err)
	// Output:
	// 256 256
	// plan: no site "moe.shared"
}

func ExampleIndexE4M3NaN() {
	codes := []byte{0x38, 0xb8, 0x7e, 0xff, 0x00}
	fmt.Println(cudadtype.IndexE4M3NaN(codes), cudadtype.IndexE4M3NaN(codes[:3]))
	// Output:
	// 3 -1
}
