package cudamem_test

import (
	"bytes"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudamem"
)

func ExampleNewMappedCommandRing() {
	alloc, err := cudamem.NewSimulatedMapped[cudamem.MappedCommandSlot](8)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	defer alloc.Free()

	ring, err := cudamem.NewMappedCommandRing(alloc)
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	seq1, slot1 := ring.EnqueuePrompt("Q: Why use devicemap?\nA: ")
	seq2, slot2 := ring.EnqueueKeyEvent(0xad, true)

	cmd1, ok1 := ring.PollSlot(slot1)
	cmd2, ok2 := ring.PollSlot(slot2)
	promptText := string(bytes.TrimRight(cmd1.Payload[:], "\x00"))

	fmt.Printf("cmd1: ok=%v seq=%d kind=%d prompt=%q\n", ok1, cmd1.Seq, cmd1.Kind, promptText)
	fmt.Printf("cmd2: ok=%v seq=%d kind=%d key=%#x pressed=%d\n", ok2, cmd2.Seq, cmd2.Kind, cmd2.Arg0, cmd2.Arg1)
	_, _ = seq1, seq2

	// Output:
	// cmd1: ok=true seq=1 kind=1 prompt="Q: Why use devicemap?\nA: "
	// cmd2: ok=true seq=2 kind=2 key=0xad pressed=1
}
