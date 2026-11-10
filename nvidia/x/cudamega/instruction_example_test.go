package cudamega_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

func ExampleInstructionRing() {
	// Two slots of each ring. On a GPU these are mapped or device memory
	// the persistent kernel polls.
	instr := make([]uint32, 2*cudamega.InstructionWords)
	done := make([]uint32, 2*cudamega.CompletionWords)
	ring, err := cudamega.NewInstructionRing(instr, done, 0)
	if err != nil {
		log.Fatal(err)
	}
	d := &stepdesc.Descriptor{
		Rows:    []stepdesc.Row{{Token: 10, Pos: 0, Slot: 0, Seq: 1}},
		Outputs: []uint32{0},
	}
	in, err := cudamega.NewInstruction(d, 1_000_000)
	if err != nil {
		log.Fatal(err)
	}
	if err := ring.Publish(&in); err != nil {
		log.Fatal(err)
	}

	// The kernel, having seen step 0's tag, reads the record and
	// completes the step.
	got, err := cudamega.DecodeInstruction(instr[:cudamega.InstructionWords], 0)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("kernel read step", got.StepID, "token", got.Rows[0].Token)
	cudamega.PutCompletion(done[:cudamega.CompletionWords], cudamega.Completion{StepID: 0, Tokens: []int32{11}})

	c, ok := ring.Poll()
	fmt.Println("host read step", c.StepID, "tokens", c.Tokens, ok)
	// Output:
	// kernel read step 0 token 10
	// host read step 0 tokens [11] true
}
