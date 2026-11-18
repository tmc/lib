package sass_test

import (
	"fmt"

	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func ExampleScoreboardBlame() {
	enc := func(ctrl cudasass.ControlCode) cudasass.Encoding {
		e, err := cudasass.EncodeControl(cudasass.Encoding{Lo: 0x7982}, ctrl, cudasass.SM121a)
		if err != nil {
			panic(err)
		}
		return e
	}

	fn := &cudasass.Function{
		Name: "kernel_math_stall",
		Instructions: []cudasass.Instruction{
			{Address: 0x0120, Opcode: "LDG.E.32", Operands: "R4, [R10.64]", Encoding: enc(cudasass.ControlCode{Stall: 1, Yield: true, WriteBarrier: 2, ReadBarrier: cudasass.NoBarrier})},
			{Address: 0x0130, Opcode: "FFMA", Operands: "R20, R21, R22, R20", Encoding: enc(cudasass.ControlCode{Stall: 1, Yield: true, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier})},
			{Address: 0x0140, Opcode: "FFMA", Operands: "R8, R4, R6, R8", Encoding: enc(cudasass.ControlCode{Stall: 4, Yield: true, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier, WaitMask: 1 << 2})},
		},
	}

	arcs, err := cudasass.ScoreboardBlame(fn, cudasass.SM121a)
	if err != nil {
		panic(err)
	}
	for _, a := range arcs {
		fmt.Println(a)
	}
	// Output:
	// 0x0120 LDG.E.32 --(b2 write, regs=R4)--> 0x0140 FFMA
}
