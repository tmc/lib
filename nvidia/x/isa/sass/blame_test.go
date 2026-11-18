package sass

import "testing"

func TestScoreboardBlame_MathStallIllusionAndMutant(t *testing.T) {
	// Victim PC 0x0050 is FFMA, separated from producer LDG (0x0000) by 4
	// independent FFMA instructions. Blame must snap back to LDG 0x0000, not 0x0040.
	fn := &Function{
		Name: "math_stall_illusion",
		Instructions: []Instruction{
			makeEncodedInst(t, 0x0000, "LDG.E.32", "R4, [R10.64]", ControlCode{Stall: 1, Yield: true, WriteBarrier: 2, ReadBarrier: NoBarrier}),
			makeEncodedInst(t, 0x0010, "FFMA", "R20, R21, R22, R20", ControlCode{Stall: 1, Yield: true, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier}),
			makeEncodedInst(t, 0x0020, "FFMA", "R23, R24, R25, R23", ControlCode{Stall: 1, Yield: true, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier}),
			makeEncodedInst(t, 0x0030, "FFMA", "R26, R27, R28, R26", ControlCode{Stall: 1, Yield: true, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier}),
			makeEncodedInst(t, 0x0040, "FFMA", "R29, R30, R31, R29", ControlCode{Stall: 1, Yield: true, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier}),
			makeEncodedInst(t, 0x0050, "FFMA", "R8, R4, R6, R8", ControlCode{Stall: 2, Yield: true, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier, WaitMask: 1 << 2}),
		},
	}

	arcs, err := ScoreboardBlame(fn, SM121a)
	if err != nil {
		t.Fatalf("ScoreboardBlame: %v", err)
	}
	if len(arcs) != 1 {
		t.Fatalf("got %d arcs, want 1", len(arcs))
	}
	arc := arcs[0]
	if arc.ProducerPC != 0x0000 || arc.WaiterPC != 0x0050 {
		t.Fatalf("got %#x -> %#x, want 0x0000 -> 0x0050", arc.ProducerPC, arc.WaiterPC)
	}
	if arc.Uncertain {
		t.Errorf("straight-line arc unexpectedly marked Uncertain")
	}
	if len(arc.SharedRegs) != 1 || arc.SharedRegs[0] != (Register{Class: GPR, Num: 4}) {
		t.Errorf("SharedRegs = %v, want [R4]", arc.SharedRegs)
	}

	// Mutant: clear the WaitMask on the victim FFMA; blame must disappear.
	mutant := &Function{
		Name:         fn.Name,
		Instructions: append([]Instruction(nil), fn.Instructions...),
	}
	mutant.Instructions[5] = makeEncodedInst(t, 0x0050, "FFMA", "R8, R4, R6, R8", ControlCode{Stall: 2, Yield: true, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier, WaitMask: 0})
	marcs, err := ScoreboardBlame(mutant, SM121a)
	if err != nil {
		t.Fatalf("mutant ScoreboardBlame: %v", err)
	}
	if len(marcs) != 0 {
		t.Fatalf("mutant without WaitMask produced %d arcs, want 0", len(marcs))
	}
}

func TestScoreboardBlame_CrossBranchUncertain(t *testing.T) {
	fn := &Function{
		Name: "cross_branch",
		Labels: map[string]uint64{
			".L_target": 0x0020,
		},
		Instructions: []Instruction{
			makeEncodedInst(t, 0x0000, "LDG.E.32", "R4, [R10.64]", ControlCode{Stall: 1, Yield: true, WriteBarrier: 1, ReadBarrier: NoBarrier}),
			makeEncodedInst(t, 0x0010, "BRA", ".L_target", ControlCode{Stall: 1, Yield: true, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier}),
			makeEncodedInst(t, 0x0020, "FFMA", "R8, R4, R6, R8", ControlCode{Stall: 2, Yield: true, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier, WaitMask: 1 << 1}),
		},
	}

	arcs, err := ScoreboardBlame(fn, SM121a)
	if err != nil {
		t.Fatalf("ScoreboardBlame: %v", err)
	}
	if len(arcs) != 1 {
		t.Fatalf("got %d arcs, want 1", len(arcs))
	}
	if !arcs[0].Uncertain {
		t.Fatalf("expected cross-branch arc to be marked Uncertain=true")
	}
}
