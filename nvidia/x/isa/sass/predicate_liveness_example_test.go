package sass_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// A guarded write may not happen, so the value it would overwrite stays live
// before it.
func ExampleLiveness_predicated() {
	b := sass.BasicBlock{Instructions: []sass.Instruction{
		{Address: 0x0, Opcode: "NOP"},
		{Address: 0x10, Predicate: "@P0", Opcode: "IADD", Operands: "R4, R2, UR6"},
	}}
	r4 := sass.Register{Class: sass.GPR, Num: 4}
	live, err := sass.Liveness(b, sass.LiveSet{r4: true}, sass.SM121a)
	if err != nil {
		log.Fatal(err)
	}
	for i, s := range live {
		fmt.Printf("after %d: %v\n", i, s.Registers())
	}
	// Output:
	// after 0: [R2 R4 P0 UR6]
	// after 1: [R4]
}
