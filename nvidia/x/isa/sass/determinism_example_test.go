package sass_test

import (
	"fmt"

	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func ExampleAuditDeterminism() {
	const sass = `.section .text.rmsnorm_f16
.text.rmsnorm_f16:
/*0000*/ S2R R2, SR_CTAID.X ;
/*0010*/ FFMA R10, R8, R8, R10 ;
/*0020*/ EXIT ;

.section .text.splitk_moe_down_bf16
.text.splitk_moe_down_bf16:
/*0000*/ S2R R2, SR_NCTAID.Z ;
/*0010*/ IMAD R4, R2, 0x4, RZ ;
/*0020*/ FFMA R10, R4, R8, R10 ;
/*0030*/ REDG.E.ADD.BF16x2 [R12.64], R10 ;
/*0040*/ EXIT ;
`
	d, err := cudasass.ParseString(sass)
	if err != nil {
		panic(err)
	}
	for _, fn := range d.Functions {
		rep := cudasass.AuditDeterminism(fn)
		tag := "PASS"
		if !rep.Pass {
			tag = "FAIL"
		}
		fmt.Printf("[%s] %s (%d findings)\n", tag, rep.Function, len(rep.Findings))
		for _, f := range rep.Findings {
			fmt.Printf("  %s %s (%s)\n", f.Kind, f.Opcode, fmt.Sprintf("%#04x", f.PC))
		}
	}
	// Output:
	// [PASS] rmsnorm_f16 (0 findings)
	// [FAIL] splitk_moe_down_bf16 (2 findings)
	//   fp-atomic REDG.E.ADD.BF16x2 (0x0030)
	//   grid-tainted-reduction FFMA (0x0020)
}
