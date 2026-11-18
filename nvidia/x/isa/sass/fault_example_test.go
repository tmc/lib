package sass_test

import (
	"fmt"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func ExampleDiagnoseFaultPC() {
	const sass = `.section .text.paged_attn_decode_v2
.text.paged_attn_decode_v2:
/*0040*/ LDC.64 R2, c[0x0][0x178] ;
/*0240*/ LDG.E.S32 R4, [R10.64] ;
/*0290*/ IMAD.WIDE R6, R4, 0x80, R2 ;
/*02c0*/ LDG.E.128 R16, [R6.64+0x0] ;
/*02d0*/ EXIT ;
`
	d, err := cudasass.ParseString(sass)
	if err != nil {
		panic(err)
	}
	k := elfinspect.Kernel{
		Name:      "paged_attn_decode_v2",
		ParamBank: 0x160,
		Params: []elfinspect.Param{
			{Ordinal: 3, Offset: 0x18, Size: 8},
		},
	}
	layout := []cudasass.FieldLayout{
		{Ordinal: 3, Name: "PagedKVArgs.BlockTable", GoType: "cuda.Slice[uint8]"},
	}

	diag, err := cudasass.DiagnoseFaultPC(d.Functions[0], 0x02c0, k, layout)
	if err != nil {
		panic(err)
	}
	fmt.Printf("PC=%#04x op=%s addr=%v\n", diag.FaultPC, diag.Instruction.Opcode, diag.AddrOperands)
	fmt.Printf("param=#%d field=%s (%s)\n", diag.ParamOrdinal, diag.Field.Name, diag.Field.GoType)
	// Output:
	// PC=0x02c0 op=LDG.E.128 addr=[[R6.64+0x0]]
	// param=#3 field=PagedKVArgs.BlockTable (cuda.Slice[uint8])
}
