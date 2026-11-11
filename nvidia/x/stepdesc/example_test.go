package stepdesc_test

import (
	"bytes"
	"context"
	"fmt"
	"log"
	"strings"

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
	// Output: 1 791 true 680
}

func ExampleReplay() {
	// echo is an executor whose next token is the row's token plus one.
	echo := stepdesc.ExecutorFunc(func(_ context.Context, d *stepdesc.Descriptor) ([]int32, error) {
		out := make([]int32, len(d.Outputs))
		for i, o := range d.Outputs {
			out[i] = d.Rows[o].Token + 1
		}
		return out, nil
	})
	var buf bytes.Buffer
	w, err := stepdesc.NewLogWriter(&buf, stepdesc.Preamble{ModelHash: "example"})
	if err != nil {
		log.Fatal(err)
	}
	for step := range 3 {
		d := &stepdesc.Descriptor{
			Header:  stepdesc.Header{StepID: uint64(step + 1)},
			Rows:    []stepdesc.Row{{Token: int32(10 + step), Pos: int32(step), Seq: 1}},
			Outputs: []uint32{0},
		}
		toks, _ := echo.Execute(context.Background(), d)
		w.WriteDescriptor(d)
		w.WriteResult(stepdesc.Result{StepID: d.StepID, Tokens: toks})
	}
	if err := w.Flush(); err != nil {
		log.Fatal(err)
	}
	rep, err := stepdesc.Replay(context.Background(), stepdesc.NewLogReader(&buf), echo, nil)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(rep.Steps, rep.Tokens, len(rep.Diverged()))
	// Output: 3 3 0
}

func ExampleCauseRanges() {
	for _, r := range stepdesc.CauseRanges() {
		owner := r.Owner
		if owner == "" {
			owner = "unclaimed"
		}
		fmt.Printf("%d-%d %s\n", r.First, r.Last, owner)
	}
	// Output:
	// 0-8 stepdesc
	// 9-13 kv cache
	// 14-15 unclaimed
	// 16-19 control plane
}

func ExampleCauseHeader() {
	h := stepdesc.CauseHeader()
	for _, line := range strings.Split(h, "\n") {
		if strings.Contains(line, "DEADLINE") {
			fmt.Println(line)
		}
	}
	// Output: #define STEPDESC_ABORT_DEADLINE 7u
}

func ExampleHeader_SetRole() {
	// Give the last 16 of 148 CTAs to background work, and pause them.
	var h stepdesc.Header
	for c := 132; c < 148; c++ {
		h.SetRole(c, stepdesc.RoleBackground)
	}
	h.Yield++
	fmt.Println(h.Role(131) == stepdesc.RoleForeground, h.Role(147) == stepdesc.RoleBackground, h.Yield%2 == 1)
	// Output: true true true
}
