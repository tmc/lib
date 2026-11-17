package obsmodel_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
	"math"
)

func ExampleInstructionMix_Total() {
	mix := obsmodel.InstructionMix{Counts: map[obsmodel.Precision]uint64{
		obsmodel.FP32: 3, obsmodel.FP16Tensor: 1,
	}}
	fmt.Println(mix.Total())
	// Output: 4
}

func ExampleInstructionMix_Dominant() {
	mix := obsmodel.InstructionMix{Counts: map[obsmodel.Precision]uint64{
		obsmodel.FP32: 3, obsmodel.FP16Tensor: 1,
	}}
	p, share, err := mix.Dominant()
	fmt.Println(p, share, err)
	// Output: fp32 0.75 <nil>
}

func ExampleAttributeFromMix() {
	mix := obsmodel.InstructionMix{Counts: map[obsmodel.Precision]uint64{
		obsmodel.FP32: math.MaxUint64, obsmodel.FP16Tensor: 2,
	}}
	attr, err := obsmodel.AttributeFromMix(mix)
	fmt.Println(attr.Known, attr.Method, err)
	// Output: false unattributed cudacensus: instruction mix total overflows uint64
}
