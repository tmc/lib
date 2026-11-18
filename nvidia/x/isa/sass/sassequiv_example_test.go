package sass_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func ExampleCompareEquiv() {
	const urForm = `	code for sm_90a
		Function : scale_idx
        /*0000*/                   LDC R1, c[0x0][0x28] ;
        /*0010*/                   ULDC.64 UR4, c[0x0][0x208] ;
        /*0020*/                   S2R R0, SR_TID.X ;
        /*0030*/                   S2UR UR6, SR_CTAID.X ;
        /*0040*/                   ULDC.64 UR8, c[0x0][0x210] ;
        /*0050*/                   UIMAD UR7, UR6, 0x80, URZ ;
        /*0060*/                   IADD3 R10, R0, UR7, RZ ;
        /*0070*/                   SHF.R.S32.HI R11, RZ, 0x1f, R10 ;
        /*0080*/                   LEA R2, P0, R10, UR8, 0x2 ;
        /*0090*/                   LEA.HI.X R3, R10, UR9, R11, 0x2, P0 ;
        /*00a0*/                   LDG.E R12, desc[UR4][R2.64] ;
        /*00b0*/                   PRMT R13, R12, 0x0123, RZ ;
        /*00c0*/                   STG.E desc[UR4][R2.64], R13 ;
        /*00d0*/                   EXIT ;
`
	const gprForm = `	code for sm_90a
		Function : scale_idx
        /*0000*/                   LDC R1, c[0x0][0x28] ;
        /*0010*/                   ULDC.64 UR4, c[0x0][0x208] ;
        /*0020*/                   S2R R0, SR_TID.X ;
        /*0030*/                   S2R R6, SR_CTAID.X ;
        /*0040*/                   LDC.64 R8, c[0x0][0x210] ;
        /*0050*/                   IMAD R7, R6, 0x80, RZ ;
        /*0060*/                   IADD3 R10, R0, R7, RZ ;
        /*0070*/                   IMAD.WIDE R2, R10, 0x4, R8 ;
        /*0080*/                   LDG.E R12, desc[UR4][R2.64] ;
        /*0090*/                   UPRMT UR13, R12, 0x0123, URZ ;
        /*00a0*/                   STG.E desc[UR4][R2.64], UR13 ;
        /*00b0*/                   EXIT ;
`
	const badPRMT = `	code for sm_90a
		Function : scale_idx
        /*0000*/                   LDC R1, c[0x0][0x28] ;
        /*0010*/                   ULDC.64 UR4, c[0x0][0x208] ;
        /*0020*/                   S2R R0, SR_TID.X ;
        /*0030*/                   S2R R6, SR_CTAID.X ;
        /*0040*/                   LDC.64 R8, c[0x0][0x210] ;
        /*0050*/                   IMAD R7, R6, 0x80, RZ ;
        /*0060*/                   IADD3 R10, R0, R7, RZ ;
        /*0070*/                   IMAD.WIDE R2, R10, 0x4, R8 ;
        /*0080*/                   LDG.E R12, desc[UR4][R2.64] ;
        /*0090*/                   PRMT R13, R12, 0x0122, RZ ;
        /*00a0*/                   STG.E desc[UR4][R2.64], R13 ;
        /*00b0*/                   EXIT ;
`
	dUR, err := sass.ParseString(urForm)
	if err != nil {
		panic(err)
	}
	dGPR, err := sass.ParseString(gprForm)
	if err != nil {
		panic(err)
	}
	dBad, err := sass.ParseString(badPRMT)
	if err != nil {
		panic(err)
	}

	fmt.Println("UR vs GPR:", sass.CompareEquiv(dUR.Functions[0], dGPR.Functions[0]).Verdict)
	fmt.Println("wrong PRMT:", sass.CompareEquiv(dUR.Functions[0], dBad.Functions[0]).Verdict)
	// Output:
	// UR vs GPR: equal
	// wrong PRMT: different
}
