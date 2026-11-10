package cudamega_test

import (
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

func TestInstructionLayout(t *testing.T) {
	if cudamega.InstructionWords*4%128 != 0 || cudamega.CompletionWords*4%128 != 0 {
		t.Errorf("slots of %d and %d bytes are not whole 128-byte lines", cudamega.InstructionWords*4, cudamega.CompletionWords*4)
	}
	if end := cudamega.InstrOutBase + cudamega.InstructionMaxRows; end > cudamega.InstructionWords {
		t.Errorf("outputs end at word %d, past the %d-word slot", end, cudamega.InstructionWords)
	}
	if end := cudamega.DoneTokenBase + cudamega.InstructionMaxRows; end > cudamega.CompletionWords {
		t.Errorf("tokens end at word %d, past the %d-word slot", end, cudamega.CompletionWords)
	}
}

func TestNewInstruction(t *testing.T) {
	rows := func(n int) []stepdesc.Row {
		r := make([]stepdesc.Row, n)
		for i := range r {
			r[i] = stepdesc.Row{Token: int32(i), Pos: int32(i), Slot: int32(i), Seq: uint32(i)}
		}
		return r
	}
	twoRanks := &stepdesc.Descriptor{Rows: rows(2), Outputs: []uint32{0, 1}}
	twoRanks.SetActive(0, 1)
	twoRanks.SetActive(1, 1)
	oneRank := &stepdesc.Descriptor{Header: stepdesc.Header{StepID: 5, Epoch: 3, Flags: stepdesc.Eager}, Rows: rows(2), Outputs: []uint32{1}}
	oneRank.SetActive(3, 2)
	tests := []struct {
		name string
		d    *stepdesc.Descriptor
		err  string
	}{
		{"one rank", oneRank, ""},
		{"no ranks", &stepdesc.Descriptor{Rows: rows(64), Outputs: []uint32{63}}, ""},
		{"two ranks", twoRanks, "2 active ranks"},
		{"too many rows", &stepdesc.Descriptor{Rows: rows(65)}, "65 rows, more than 64"},
		{"invalid descriptor", &stepdesc.Descriptor{Rows: rows(1), Outputs: []uint32{1}}, "names row 1 of 1"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			in, err := cudamega.NewInstruction(tt.d, 1000)
			if tt.err != "" {
				if err == nil || !strings.Contains(err.Error(), tt.err) {
					t.Fatalf("err = %v, want one containing %q", err, tt.err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if in.StepID != tt.d.StepID || in.Epoch != tt.d.Epoch || in.Flags != tt.d.Flags || in.BudgetNs != 1000 ||
				!reflect.DeepEqual(in.Rows, tt.d.Rows) || !reflect.DeepEqual(in.Outputs, tt.d.Outputs) {
				t.Fatalf("instruction %+v does not carry descriptor %+v", in, tt.d)
			}
		})
	}
}

func TestInstructionRoundTrip(t *testing.T) {
	instr := make([]uint32, 3*cudamega.InstructionWords)
	done := make([]uint32, 3*cudamega.CompletionWords)
	const base = 1<<32 - 2
	r, err := cudamega.NewInstructionRing(instr, done, base)
	if err != nil {
		t.Fatal(err)
	}
	want := cudamega.Instruction{
		StepID: base, Epoch: 1 << 40, BudgetNs: 1<<33 + 7, Flags: stepdesc.Trace, Abort: 0,
		Rows:    []stepdesc.Row{{Token: -1, Pos: 2, Slot: 3, Seq: 1 << 31}, {Token: 9, Pos: 8, Slot: 7, Seq: 6}},
		Outputs: []uint32{1, 0},
	}
	if err := r.Publish(&want); err != nil {
		t.Fatal(err)
	}
	slot := instr[(base%3)*cudamega.InstructionWords:][:cudamega.InstructionWords]
	if slot[cudamega.InstrTag] != cudamega.InstructionTag(base) {
		t.Fatalf("tag %#x, want %#x", slot[cudamega.InstrTag], cudamega.InstructionTag(base))
	}
	got, err := cudamega.DecodeInstruction(slot, base)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("decoded %+v, want %+v", got, want)
	}
	if _, err := cudamega.DecodeInstruction(slot, base+3); err == nil {
		t.Fatal("decoded step base as step base+3")
	}

	// Two more steps fill the ring; a fourth must wait for a completion.
	for s := uint64(base + 1); s < base+3; s++ {
		if err := r.Publish(&cudamega.Instruction{StepID: s}); err != nil {
			t.Fatal(err)
		}
	}
	if err := r.Publish(&cudamega.Instruction{StepID: base + 3}); !errors.Is(err, cudamega.ErrRingFull) {
		t.Fatalf("publish into a full ring: %v, want ErrRingFull", err)
	}
	if _, ok := r.Poll(); ok {
		t.Fatal("poll returned a completion the kernel never wrote")
	}
	if err := cudamega.PutCompletion(done[(base%3)*cudamega.CompletionWords:][:cudamega.CompletionWords],
		cudamega.Completion{StepID: base, Tokens: []int32{4, 5}}); err != nil {
		t.Fatal(err)
	}
	c, ok := r.Poll()
	if !ok || c.StepID != base || c.Cause != 0 || !reflect.DeepEqual(c.Tokens, []int32{4, 5}) {
		t.Fatalf("poll = %+v, %v; want step %d tokens [4 5]", c, ok, uint64(base))
	}
	if err := r.Publish(&cudamega.Instruction{StepID: base + 3}); err != nil {
		t.Fatalf("publish after the slot's completion was read: %v", err)
	}
	if err := r.Publish(&cudamega.Instruction{StepID: base + 5}); err == nil {
		t.Fatal("published a step out of order")
	}
	if err := r.Publish(&cudamega.Instruction{StepID: base + 4, Stop: true, Rows: make([]stepdesc.Row, 1)}); err == nil {
		t.Fatal("published a stop instruction with rows")
	}
}

func TestDecodeInstructionRefuses(t *testing.T) {
	instr := make([]uint32, cudamega.InstructionWords)
	done := make([]uint32, cudamega.CompletionWords)
	r, err := cudamega.NewInstructionRing(instr, done, 0)
	if err != nil {
		t.Fatal(err)
	}
	in := &cudamega.Instruction{Rows: []stepdesc.Row{{Token: 1}}, Outputs: []uint32{0}}
	if err := r.Publish(in); err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name string
		word int
		val  uint32
		err  string
	}{
		{"version", cudamega.InstrVersion, 2, "version 2"},
		{"step", cudamega.InstrStepHi, 1, "in the slot of step 0"},
		{"control", cudamega.InstrControl, 2, "control word"},
		{"stop with rows", cudamega.InstrControl, cudamega.InstructionStop, "stop instruction has 1 rows"},
		{"reserved", cudamega.InstrControl + 1, 1, "reserved word"},
		{"rows", cudamega.InstrRows, cudamega.InstructionMaxRows + 1, "more than 64"},
		{"outputs past rows", cudamega.InstrOutputs, 2, "2 outputs for 1 rows"},
		{"output index", cudamega.InstrOutBase, 1, "names row 1 of 1"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			slot := append([]uint32(nil), instr...)
			slot[tt.word] = tt.val
			_, err := cudamega.DecodeInstruction(slot, 0)
			if err == nil || !strings.Contains(err.Error(), tt.err) {
				t.Fatalf("err = %v, want one containing %q", err, tt.err)
			}
		})
	}
	if _, err := cudamega.DecodeInstruction(instr, 0); err != nil {
		t.Fatalf("unmodified slot: %v", err)
	}
}
