package sass_test

import (
	"fmt"

	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func ExampleCompareWithWitness() {
	const listing = `.section .text.k
.text.k:
/*0000*/ LDC R2, c[0x0][0x160] ;
/*0010*/ LDC R3, c[0x0][0x164] ;
/*0020*/ FADD.FTZ.RN R4, R2, R3 ;
/*0030*/ FMUL.FTZ.RN R5, R2, 0x3f800000 ;
/*0040*/ FADD.FTZ.RN R6, R4, R5 ;
/*0050*/ STG.E [R0.64], R6 ;
/*0060*/ EXIT ;
`
	d, err := cudasass.ParseString(listing)
	if err != nil {
		panic(err)
	}
	orig := d.Functions[0]
	scrambled, err := cudasass.Scramble(orig, 7)
	if err != nil {
		panic(err)
	}

	res, pairs := cudasass.CompareWithWitness(orig, scrambled)
	fmt.Printf("scrambled verdict: %s (%d witness pairs)\n", res.Verdict, len(pairs))
	for _, p := range pairs {
		fmt.Printf("  root=%s equal=%v\n", p.Root, p.Equal)
	}

	// Mutate one rounding bit: FADD.FTZ.RN -> FADD.FTZ.RZ.
	mutant := *scrambled
	mutant.Instructions = append([]cudasass.Instruction(nil), scrambled.Instructions...)
	for i := range mutant.Instructions {
		if mutant.Instructions[i].Opcode == "FADD.FTZ.RN" {
			mutant.Instructions[i].Opcode = "FADD.FTZ.RZ"
			break
		}
	}
	mres, _ := cudasass.CompareWithWitness(orig, &mutant)
	fmt.Printf("mutant verdict: %s\n", mres.Verdict)
	// Output:
	// scrambled verdict: equal (1 witness pairs)
	//   root=exit:0.0 equal=true
	// mutant verdict: different
}
