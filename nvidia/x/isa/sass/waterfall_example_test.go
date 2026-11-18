package sass_test

import (
	"fmt"

	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func ExampleFunction_WaterfallTrace() {
	enc := func(ctrl cudasass.ControlCode) cudasass.Encoding {
		e, err := cudasass.EncodeControl(cudasass.Encoding{Lo: 0x7982}, ctrl, cudasass.SM121a)
		if err != nil {
			panic(err)
		}
		return e
	}

	fn := &cudasass.Function{
		Name: "mxfp4_gemv",
		Instructions: []cudasass.Instruction{
			{Address: 0x0000, Opcode: "LDG.E.128", Operands: "R4, [R2.64]", Encoding: enc(cudasass.ControlCode{Stall: 6, Yield: true, WriteBarrier: 2, ReadBarrier: cudasass.NoBarrier})},
			{Address: 0x0010, Opcode: "IADD3", Operands: "R10, R10, 0x10, RZ", Encoding: enc(cudasass.ControlCode{Stall: 2, Yield: true, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier})},
			{Address: 0x0020, Opcode: "FFMA", Operands: "R8, R4, R10, R8", Encoding: enc(cudasass.ControlCode{Stall: 4, Yield: true, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier, WaitMask: 1 << 2})},
		},
	}

	tr, err := fn.WaterfallTrace(cudasass.WaterfallOptions{Arch: cudasass.SM121a, WarpSlots: 2})
	if err != nil {
		panic(err)
	}
	fmt.Printf("function=%s slots=%d model=%q events=%d\n",
		tr.Metadata.Function, tr.Metadata.WarpSlots, tr.Metadata.TimingModel, len(tr.TraceEvents))
	for _, ev := range tr.TraceEvents {
		if ev.Phase == "X" {
			fmt.Printf("  slot=%d ts=%d dur=%d %s\n", ev.TID, ev.TS, ev.Dur, ev.Name)
		}
	}
	// Output:
	// function=mxfp4_gemv slots=2 model="stall-field order (not latency)" events=7
	//   slot=0 ts=0 dur=6 0x0000 LDG.E.128
	//   slot=1 ts=0 dur=2 0x0010 IADD3
	//   slot=0 ts=6 dur=4 0x0020 FFMA
}
