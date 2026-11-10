package main

import (
	"fmt"
	"testing"
)

// spinBracketSlack bounds how much longer than a spin kernel's own measured
// duration the GEMM tick bracket around it may be under CUDA Graph replay.
const spinBracketSlack = 0.15

// checkSpinBracket checks the GEMM tick bracket around one spin kernel of
// TestServeIKETGraphReplayGEMMTimestampsGPU against the kernel's own
// %globaltimer duration in the same launch. The spin kernel runs for at
// least target ns. The bracket must contain the kernel: its stamps read the
// same timer before the kernel starts and after it ends. Under replay the
// graph launches every node from the device, so the bracket may exceed the
// kernel by at most spinBracketSlack of the kernel's duration. Eager
// launches leave the device idle while the host submits the next kernel,
// so a loaded host can widen an eager bracket without bound, and it gets no
// upper bound.
func checkSpinBracket(target, spin, bracket uint64, replay bool) error {
	if spin < target {
		return fmt.Errorf("spin kernel measured %d ns, want at least its %d ns target", spin, target)
	}
	if bracket < spin {
		return fmt.Errorf("bracket %d ns is shorter than the %d ns spin kernel inside it", bracket, spin)
	}
	if replay && float64(bracket-spin) > spinBracketSlack*float64(spin) {
		return fmt.Errorf("bracket %d ns exceeds the %d ns spin kernel inside it by more than %.0f%%", bracket, spin, 100*spinBracketSlack)
	}
	return nil
}

func TestCheckSpinBracket(t *testing.T) {
	tests := []struct {
		name                  string
		target, spin, bracket uint64
		replay, ok            bool
	}{
		// Brackets from the grouped runs on an L4, where eager node 0
		// failed the old eager-versus-replay bound in runs 03, 05 and 09.
		// Those runs did not record spin durations; these are each
		// target rounded up to the L4's 1024 ns %globaltimer step.
		{"eager host gap", 50_000, 50_176, 61_440, false, true},
		{"replay run 03", 50_000, 50_176, 51_200, true, true},
		{"replay run 09", 50_000, 50_176, 50_176, true, true},
		{"eager passing run", 100_000, 100_352, 103_424, false, true},
		{"replay passing run", 150_000, 150_528, 151_552, true, true},
		{"replay wide", 50_000, 50_176, 61_440, true, false},
		{"bracket inside kernel", 50_000, 50_176, 49_152, false, false},
		{"replay bracket inside kernel", 50_000, 50_176, 49_152, true, false},
		{"spin not recorded", 50_000, 0, 51_200, false, false},
	}
	for _, tt := range tests {
		err := checkSpinBracket(tt.target, tt.spin, tt.bracket, tt.replay)
		if (err == nil) != tt.ok {
			t.Errorf("%s: checkSpinBracket(%d, %d, %d, %v) = %v, want ok %v", tt.name, tt.target, tt.spin, tt.bracket, tt.replay, err, tt.ok)
		}
	}
}
