package sass_test

import (
	"fmt"

	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func ExampleCompareOpTables() {
	enc := func(ctrl cudasass.ControlCode) cudasass.Encoding {
		e, err := cudasass.EncodeControl(cudasass.Encoding{Lo: 0x7982}, ctrl, cudasass.SM121a)
		if err != nil {
			panic(err)
		}
		return e
	}

	fn := &cudasass.Function{
		Name: "sample",
		Instructions: []cudasass.Instruction{
			{Address: 0x0000, Opcode: "FFMA", Operands: "R8, R4, R6, R8", Encoding: enc(cudasass.ControlCode{Stall: 5, Yield: true, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier})},
			{Address: 0x0010, Opcode: "LDG.E.32", Operands: "R4, [R2.64]", Encoding: enc(cudasass.ControlCode{Stall: 2, Yield: true, WriteBarrier: 2, ReadBarrier: cudasass.NoBarrier})},
		},
	}

	claims := []cudasass.OpTableClaim{
		{Opcode: "FFMA", Pipe: "fma_pipe", ScoreboardType: "fixed", MinWaitNeeded: 5},
		{Opcode: "LDG", Pipe: "lsu_pipe", ScoreboardType: "variable-barrier", MinWaitNeeded: 0},
	}

	rows, err := cudasass.CompareOpTables(fn, cudasass.SM121a, claims)
	if err != nil {
		panic(err)
	}
	for _, r := range rows {
		fmt.Println(r)
	}
	// Output:
	// FFMA     pipe=fma_pipe   sb=fixed            table_min_wait=5  ptxas_obs=5   sass_obs=5..5 (barriers=0)    silicon=unmeasured (host-only)
	// LDG      pipe=lsu_pipe   sb=variable-barrier table_min_wait=0  ptxas_obs=n/a sass_obs=2..2 (barriers=1)    silicon=unmeasured (host-only)
}
