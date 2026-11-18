package sass

import (
	"testing"
)

func TestScrambleAndCompareWithWitness(t *testing.T) {
	sass := `.section .text.add_mul
.text.add_mul:
/*0000*/ LDC R2, c[0x0][0x160] ;
/*0010*/ LDC R3, c[0x0][0x164] ;
/*0020*/ FADD.FTZ.RN R4, R2, R3 ;
/*0030*/ FMUL.FTZ.RN R5, R2, 0x3f800000 ;
/*0040*/ FADD.FTZ.RN R6, R4, R5 ;
/*0050*/ STG.E [R0.64], R6 ;
/*0060*/ EXIT ;
`
	d, err := ParseString(sass)
	if err != nil {
		t.Fatalf("ParseString: %v", err)
	}
	orig := d.Functions[0]

	scrambled, err := Scramble(orig, 42)
	if err != nil {
		t.Fatalf("Scramble: %v", err)
	}

	// Verify the scrambler actually changed the listing text.
	changed := 0
	for i := range orig.Instructions {
		if orig.Instructions[i].Operands != scrambled.Instructions[i].Operands ||
			orig.Instructions[i].Opcode != scrambled.Instructions[i].Opcode {
			changed++
		}
	}
	if changed == 0 {
		t.Fatal("Scramble produced an identical listing")
	}

	res, witness := CompareWithWitness(orig, scrambled)
	if res.Verdict != Equal {
		t.Fatalf("CompareWithWitness(orig, scrambled) = %v (%s), want Equal", res.Verdict, res.Reason)
	}
	if len(witness) == 0 {
		t.Fatal("expected non-empty witness pairs for Equal verdict")
	}
	for _, w := range witness {
		if !w.Equal {
			t.Errorf("unexpected unequal witness pair: %s", w)
		}
	}

	// Mutant: flip rounding mode FADD.FTZ.RN -> FADD.FTZ.RZ on one instruction.
	mutant := &Function{
		Name:         scrambled.Name,
		BaseAddress:  scrambled.BaseAddress,
		Instructions: append([]Instruction(nil), scrambled.Instructions...),
	}
	mutated := false
	for i := range mutant.Instructions {
		if mutant.Instructions[i].Opcode == "FADD.FTZ.RN" {
			mutant.Instructions[i].Opcode = "FADD.FTZ.RZ"
			mutated = true
			break
		}
	}
	if !mutated {
		t.Fatal("failed to apply rounding-mode mutant")
	}

	mres, _ := CompareWithWitness(orig, mutant)
	if mres.Verdict != Different {
		t.Fatalf("CompareWithWitness(orig, mutant) = %v (%s), want Different", mres.Verdict, mres.Reason)
	}
}
