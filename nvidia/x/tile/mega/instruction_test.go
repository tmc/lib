package mega_test

import (
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func TestInstructionLayout(t *testing.T) {
	if mega.InstructionWords*4%128 != 0 || mega.CompletionWords*4%128 != 0 {
		t.Errorf("slots of %d and %d bytes are not whole 128-byte lines", mega.InstructionWords*4, mega.CompletionWords*4)
	}
	if end := mega.InstrOutBase + mega.InstructionMaxRows; end > mega.InstructionWords {
		t.Errorf("outputs end at word %d, past the %d-word slot", end, mega.InstructionWords)
	}
	if end := mega.DoneTokenBase + mega.InstructionMaxRows; end > mega.CompletionWords {
		t.Errorf("tokens end at word %d, past the %d-word slot", end, mega.CompletionWords)
	}
}

func TestNewInstruction(t *testing.T) {
	rows := func(n int) []mega.Row {
		r := make([]mega.Row, n)
		for i := range r {
			r[i] = mega.Row{Token: int32(i), Pos: int32(i), Slot: int32(i), Seq: uint32(i)}
		}
		return r
	}
	twoRanks := &mega.Descriptor{Rows: rows(2), Outputs: []uint32{0, 1}}
	twoRanks.SetActive(0, 1)
	twoRanks.SetActive(1, 1)
	oneRank := &mega.Descriptor{Header: mega.Header{StepID: 5, Epoch: 3, Flags: mega.Eager}, Rows: rows(2), Outputs: []uint32{1}}
	oneRank.SetActive(3, 2)
	tests := []struct {
		name string
		d    *mega.Descriptor
		err  string
	}{
		{"one rank", oneRank, ""},
		{"no ranks", &mega.Descriptor{Rows: rows(64), Outputs: []uint32{63}}, ""},
		{"two ranks", twoRanks, "2 active ranks"},
		{"too many rows", &mega.Descriptor{Rows: rows(65)}, "65 rows, more than 64"},
		{"invalid descriptor", &mega.Descriptor{Rows: rows(1), Outputs: []uint32{1}}, "names row 1 of 1"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			in, err := mega.NewInstruction(tt.d, 1000)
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
	instr := make([]uint32, 3*mega.InstructionWords)
	done := make([]uint32, 3*mega.CompletionWords)
	const base = 1<<32 - 2
	r, err := mega.NewInstructionRing(instr, done, base)
	if err != nil {
		t.Fatal(err)
	}
	want := mega.Instruction{
		StepID: base, Epoch: 1 << 40, BudgetNs: 1<<33 + 7, Flags: mega.Trace, Abort: 0,
		Rows:    []mega.Row{{Token: -1, Pos: 2, Slot: 3, Seq: 1 << 31}, {Token: 9, Pos: 8, Slot: 7, Seq: 6}},
		Outputs: []uint32{1, 0},
	}
	if err := r.Publish(&want); err != nil {
		t.Fatal(err)
	}
	slot := instr[(base%3)*mega.InstructionWords:][:mega.InstructionWords]
	if slot[mega.InstrTag] != mega.InstructionTag(base) {
		t.Fatalf("tag %#x, want %#x", slot[mega.InstrTag], mega.InstructionTag(base))
	}
	got, err := mega.DecodeInstruction(slot, base)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("decoded %+v, want %+v", got, want)
	}
	if _, err := mega.DecodeInstruction(slot, base+3); err == nil {
		t.Fatal("decoded step base as step base+3")
	}

	// Two more steps fill the ring; a fourth must wait for a completion.
	for s := uint64(base + 1); s < base+3; s++ {
		if err := r.Publish(&mega.Instruction{StepID: s}); err != nil {
			t.Fatal(err)
		}
	}
	if err := r.Publish(&mega.Instruction{StepID: base + 3}); !errors.Is(err, mega.ErrRingFull) {
		t.Fatalf("publish into a full ring: %v, want ErrRingFull", err)
	}
	if _, ok := r.Poll(); ok {
		t.Fatal("poll returned a completion the kernel never wrote")
	}
	if err := mega.PutCompletion(done[(base%3)*mega.CompletionWords:][:mega.CompletionWords],
		mega.Completion{StepID: base, Tokens: []int32{4, 5}}); err != nil {
		t.Fatal(err)
	}
	c, ok := r.Poll()
	if !ok || c.StepID != base || c.Cause != 0 || !reflect.DeepEqual(c.Tokens, []int32{4, 5}) {
		t.Fatalf("poll = %+v, %v; want step %d tokens [4 5]", c, ok, uint64(base))
	}
	if err := r.Publish(&mega.Instruction{StepID: base + 3}); err != nil {
		t.Fatalf("publish after the slot's completion was read: %v", err)
	}
	if err := r.Publish(&mega.Instruction{StepID: base + 5}); err == nil {
		t.Fatal("published a step out of order")
	}
	if err := r.Publish(&mega.Instruction{StepID: base + 4, Stop: true, Rows: make([]mega.Row, 1)}); err == nil {
		t.Fatal("published a stop instruction with rows")
	}
}

func TestDecodeInstructionRefuses(t *testing.T) {
	instr := make([]uint32, mega.InstructionWords)
	done := make([]uint32, mega.CompletionWords)
	r, err := mega.NewInstructionRing(instr, done, 0)
	if err != nil {
		t.Fatal(err)
	}
	in := &mega.Instruction{Rows: []mega.Row{{Token: 1}}, Outputs: []uint32{0}}
	if err := r.Publish(in); err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name string
		word int
		val  uint32
		err  string
	}{
		{"version", mega.InstrVersion, 2, "version 2"},
		{"step", mega.InstrStepHi, 1, "in the slot of step 0"},
		{"control", mega.InstrControl, 2, "control word"},
		{"stop with rows", mega.InstrControl, mega.InstructionStop, "stop instruction has 1 rows"},
		{"reserved", mega.InstrControl + 1, 1, "reserved word"},
		{"rows", mega.InstrRows, mega.InstructionMaxRows + 1, "more than 64"},
		{"outputs past rows", mega.InstrOutputs, 2, "2 outputs for 1 rows"},
		{"output index", mega.InstrOutBase, 1, "names row 1 of 1"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			slot := append([]uint32(nil), instr...)
			slot[tt.word] = tt.val
			_, err := mega.DecodeInstruction(slot, 0)
			if err == nil || !strings.Contains(err.Error(), tt.err) {
				t.Fatalf("err = %v, want one containing %q", err, tt.err)
			}
		})
	}
	if _, err := mega.DecodeInstruction(instr, 0); err != nil {
		t.Fatalf("unmodified slot: %v", err)
	}
}
