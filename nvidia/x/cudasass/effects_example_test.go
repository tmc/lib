package cudasass_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/cudasass"
)

// A kernel that copies a float4 from in to out[1].
const copySASS = `
.section .text.copy4,"ax",@progbits
.text.copy4:
        /*0000*/                   LDC.64 R2, c[0x0][0x218] ;
        /*0010*/                   LDC.64 R4, c[0x0][0x210] ;
        /*0020*/                   LDG.E.128 R8, desc[UR4][R2.64] ;
        /*0030*/                   STG.E.128 desc[UR4][R4.64+0x10], R8 ;
        /*0040*/                   EXIT ;
`

func ExampleExtractEffects() {
	d, err := cudasass.ParseString(copySASS)
	if err != nil {
		log.Fatal(err)
	}
	// copy4(float4 *out, const float4 *in) on sm_90.
	layout := cudasass.ParamLayout{Base: 0x210, Size: 16, Params: []cudasass.Param{{0, 0, 8}, {1, 8, 8}}}
	e, err := cudasass.ExtractEffects(d.Function("copy4"), layout)
	if err != nil {
		log.Fatal(err)
	}
	for _, p := range e.Params {
		fmt.Printf("param at %d: read=%v write=%v align=%d extent=%d\n", p.Offset, p.Read, p.Write, p.Align, p.Extent)
	}
	// Output:
	// param at 0: read=false write=true align=16 extent=32
	// param at 8: read=true write=false align=16 extent=16
}
