package cuptix_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func ExampleOutputGranularity_String() {
	fmt.Println(cuptix.GranularityGPU)
	fmt.Println(cuptix.GranularitySM)
	fmt.Println(cuptix.GranularitySMSP)
	// Output:
	// GPU
	// SM
	// SMSP
}

func ExampleInstructionCensus() {
	dis := &sass.Disassembly{
		Functions: []*sass.Function{
			{
				Name: "VectorAdd",
				Instructions: []sass.Instruction{
					{Address: 0x00, Opcode: "MOV"},
					{Address: 0x10, Opcode: "IADD3"},
					{Address: 0x20, Opcode: "RET"},
				},
			},
		},
	}

	census := cuptix.InstructionCensus(dis)
	fmt.Println(census["VectorAdd"])
	// Output:
	// 3
}
