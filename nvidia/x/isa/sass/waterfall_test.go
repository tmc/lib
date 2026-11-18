package sass

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

func makeEncodedInst(t *testing.T, addr uint64, opcode, operands string, ctrl ControlCode) Instruction {
	t.Helper()
	base := Encoding{Lo: 0x0000000000007982, Hi: 0x0000000000000000}
	enc, err := EncodeControl(base, ctrl, SM121a)
	if err != nil {
		t.Fatalf("EncodeControl: %v", err)
	}
	return Instruction{
		Address:  addr,
		Opcode:   opcode,
		Operands: operands,
		Encoding: enc,
	}
}

func TestWaterfallTrace(t *testing.T) {
	fn := &Function{
		Name: "waterfall_demo",
		Instructions: []Instruction{
			makeEncodedInst(t, 0x0000, "LDG.E.32", "R4, [R2.64]", ControlCode{Stall: 5, Yield: true, WriteBarrier: 2, ReadBarrier: NoBarrier}),
			makeEncodedInst(t, 0x0010, "IADD3", "R6, R6, 0x1, RZ", ControlCode{Stall: 2, Yield: true, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier}),
			makeEncodedInst(t, 0x0020, "FFMA", "R8, R4, R6, R8", ControlCode{Stall: 4, Yield: true, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier, WaitMask: 1 << 2}),
		},
	}

	tr, err := fn.WaterfallTrace(WaterfallOptions{Arch: SM121a, WarpSlots: 2})
	if err != nil {
		t.Fatalf("WaterfallTrace: %v", err)
	}
	if !strings.Contains(tr.Metadata.TimingModel, "stall-field order") {
		t.Fatalf("TimingModel = %q, want stall-field order label", tr.Metadata.TimingModel)
	}
	if tr.Metadata.WarpSlots != 2 {
		t.Fatalf("WarpSlots = %d, want 2", tr.Metadata.WarpSlots)
	}

	var metaTracks, xEvents, flowStarts, flowEnds int
	var firstDur uint64
	for _, ev := range tr.TraceEvents {
		switch ev.Phase {
		case "M":
			metaTracks++
		case "X":
			xEvents++
			if firstDur == 0 {
				firstDur = ev.Dur
			}
			if ev.Args["timing_model"] != waterfallTimingModel {
				t.Errorf("event %s missing timing_model label", ev.Name)
			}
		case "s":
			flowStarts++
		case "f":
			flowEnds++
		}
	}
	if metaTracks != 2 {
		t.Errorf("metaTracks = %d, want 2", metaTracks)
	}
	if xEvents != 3 {
		t.Errorf("xEvents = %d, want 3", xEvents)
	}
	if firstDur != 5 {
		t.Errorf("first event dur = %d, want 5 (from stall field)", firstDur)
	}
	if flowStarts != 1 || flowEnds != 1 {
		t.Errorf("flow events = (%d, %d), want (1, 1)", flowStarts, flowEnds)
	}

	var buf bytes.Buffer
	if err := fn.WriteWaterfallJSON(&buf, WaterfallOptions{Arch: SM121a, WarpSlots: 2}); err != nil {
		t.Fatalf("WriteWaterfallJSON: %v", err)
	}
	var roundTrip WaterfallTrace
	if err := json.Unmarshal(buf.Bytes(), &roundTrip); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}
	if len(roundTrip.TraceEvents) != len(tr.TraceEvents) {
		t.Errorf("round-trip events = %d, want %d", len(roundTrip.TraceEvents), len(tr.TraceEvents))
	}
}

func TestWaterfallTraceMutantZeroStall(t *testing.T) {
	// Mutant: zeroing out the stall field and wait mask on a dependent kernel
	// must produce a visibly different waterfall (dur drops from 5 to 1, flow disappears).
	orig := &Function{
		Name: "k",
		Instructions: []Instruction{
			makeEncodedInst(t, 0x0000, "LDG.E.32", "R4, [R2.64]", ControlCode{Stall: 5, WriteBarrier: 2, ReadBarrier: NoBarrier}),
			makeEncodedInst(t, 0x0010, "FFMA", "R8, R4, R6, R8", ControlCode{Stall: 4, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier, WaitMask: 1 << 2}),
		},
	}
	mutant := &Function{
		Name: "k",
		Instructions: []Instruction{
			makeEncodedInst(t, 0x0000, "LDG.E.32", "R4, [R2.64]", ControlCode{Stall: 0, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier}),
			makeEncodedInst(t, 0x0010, "FFMA", "R8, R4, R6, R8", ControlCode{Stall: 0, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier}),
		},
	}

	trOrig, err := orig.WaterfallTrace(WaterfallOptions{Arch: SM121a, WarpSlots: 1})
	if err != nil {
		t.Fatalf("orig WaterfallTrace: %v", err)
	}
	trMut, err := mutant.WaterfallTrace(WaterfallOptions{Arch: SM121a, WarpSlots: 1})
	if err != nil {
		t.Fatalf("mutant WaterfallTrace: %v", err)
	}

	if len(trOrig.TraceEvents) <= len(trMut.TraceEvents) {
		t.Fatalf("mutant should have fewer events (no scoreboard flow): orig=%d mut=%d", len(trOrig.TraceEvents), len(trMut.TraceEvents))
	}
}

func TestWaterfallTraceUnsupportedArch(t *testing.T) {
	fn := &Function{
		Name: "k",
		Instructions: []Instruction{
			makeEncodedInst(t, 0x0000, "NOP", "", ControlCode{Stall: 1, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier}),
		},
	}
	if _, err := fn.WaterfallTrace(WaterfallOptions{Arch: "sm_90"}); err == nil {
		t.Fatal("expected error for uncalibrated arch sm_90")
	}
}
