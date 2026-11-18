package sass

import (
	"errors"
	"strings"
	"testing"

	cudaerrors "github.com/tmc/lib/nvidia/x/cuda"
)

func TestCompareOpTables_AndMutant(t *testing.T) {
	fn := &Function{
		Name: "probe_sample",
		Instructions: []Instruction{
			makeEncodedInst(t, 0x0000, "FFMA", "R8, R4, R6, R8", ControlCode{Stall: 5, Yield: true, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier}),
			makeEncodedInst(t, 0x0010, "LDG.E.32", "R4, [R2.64]", ControlCode{Stall: 2, Yield: true, WriteBarrier: 2, ReadBarrier: NoBarrier}),
		},
	}

	claims := []OpTableClaim{
		{Opcode: "FFMA", Pipe: "fma_pipe", ScoreboardType: "fixed", MinWaitNeeded: 5},
		{Opcode: "LDG", Pipe: "lsu_pipe", ScoreboardType: "variable-barrier", MinWaitNeeded: 0},
	}

	rows, err := CompareOpTables(fn, SM121a, claims)
	if err != nil {
		t.Fatalf("CompareOpTables: %v", err)
	}
	if len(rows) != 2 {
		t.Fatalf("got %d rows, want 2", len(rows))
	}
	for _, r := range rows {
		if r.Mismatch != "" {
			t.Errorf("unexpected mismatch on %s: %s", r.Opcode, r.Mismatch)
		}
		if !errors.Is(r.SiliconErr, cudaerrors.ErrHardwarePending) {
			t.Errorf("%s SiliconErr = %v, want ErrHardwarePending", r.Opcode, r.SiliconErr)
		}
	}

	// Mutant: claim FFMA has MinWaitNeeded=2 (disagrees with ObservedLatencies=5)
	// and LDG is fixed-scoreboard (disagrees with observed wr=2 barrier).
	mutantClaims := []OpTableClaim{
		{Opcode: "FFMA", Pipe: "fma_pipe", ScoreboardType: "fixed", MinWaitNeeded: 2},
		{Opcode: "LDG", Pipe: "lsu_pipe", ScoreboardType: "fixed", MinWaitNeeded: 0},
	}
	mrows, err := CompareOpTables(fn, SM121a, mutantClaims)
	if err != nil {
		t.Fatalf("mutant CompareOpTables: %v", err)
	}
	for _, r := range mrows {
		if r.Mismatch == "" {
			t.Errorf("mutant %s produced no mismatch, expected disagreement", r.Opcode)
		}
		if r.Opcode == "FFMA" && !strings.Contains(r.Mismatch, "MIN_WAIT_NEEDED=2") {
			t.Errorf("FFMA mismatch = %q, want MIN_WAIT_NEEDED=2", r.Mismatch)
		}
		if r.Opcode == "LDG" && !strings.Contains(r.Mismatch, "barrier") {
			t.Errorf("LDG mismatch = %q, want barrier", r.Mismatch)
		}
	}
}
