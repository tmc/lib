package stepdesc_test

import (
	"bytes"
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/stepdesc"
)

func Example() {
	d := &stepdesc.Descriptor{
		Header: stepdesc.Header{StepID: 1, Flags: stepdesc.Eager},
		Rows:   []stepdesc.Row{{Token: 791, Pos: 4, Slot: 0, Seq: 1}},
		// The one row produces the next token of sequence 1.
		Outputs: []uint32{0},
	}
	var buf bytes.Buffer
	if err := stepdesc.Encode(&buf, d); err != nil {
		log.Fatal(err)
	}
	got, err := stepdesc.Decode(&buf)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(got.StepID, got.Rows[0].Token, got.Flags&stepdesc.Eager != 0, d.Size())
	// Output: 1 791 true 608
}
