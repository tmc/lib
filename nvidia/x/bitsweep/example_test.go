package bitsweep_test

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/bitsweep"
)

// This example sweeps every bfloat16 pattern through a widening to float32,
// written the way a kernel would (a shift), against a reference that decodes
// the bfloat16 fields arithmetically.
func Example() {
	s := bitsweep.Spec{
		In: bitsweep.BFloat16,
		Eval: func(in, out []uint32) error {
			for i, x := range in {
				out[i] = x << 16
			}
			return nil
		},
		Want: func(x uint32) uint32 {
			sign, exp, man := x>>15, int(x>>7&0xff), float64(x&0x7f)
			var v float64
			switch exp {
			case 0xff:
				if man != 0 {
					return math.Float32bits(float32(math.NaN()))
				}
				v = math.Inf(1)
			case 0:
				v = math.Ldexp(man, -133)
			default:
				v = math.Ldexp(128+man, exp-134)
			}
			if sign != 0 {
				v = -v
			}
			return math.Float32bits(float32(v))
		},
		Equal: bitsweep.ULP(bitsweep.Float32, 0),
	}
	if err := bitsweep.Control(s, []uint32{0, 0x8001, 0x3f80, 0xff80, 0x7fc1}); err != nil {
		fmt.Println(err)
		return
	}
	tally, err := bitsweep.Sweep(s)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Print(tally)
	fmt.Println(tally.Err())
	// Output:
	// +0                     1 compared            0 mismatched
	// -0                     1 compared            0 mismatched
	// +subnormal           127 compared            0 mismatched
	// -subnormal           127 compared            0 mismatched
	// +normal            32512 compared            0 mismatched
	// -normal            32512 compared            0 mismatched
	// +inf                   1 compared            0 mismatched
	// -inf                   1 compared            0 mismatched
	// +nan                 127 compared            0 mismatched
	// -nan                 127 compared            0 mismatched
	// total              65536 compared            0 mismatched
	// <nil>
}
