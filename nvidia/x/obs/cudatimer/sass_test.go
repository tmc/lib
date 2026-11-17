package cudatimer

import (
	"strings"
	"testing"
)

// TestJudgeLoops checks the SASS gate's judge on loop reads as the GB10
// cubin showed them, and on mutants it must reject.
func TestJudgeLoops(t *testing.T) {
	tests := []struct {
		name    string
		kernel  string
		loops   [][]string
		wantErr string
	}{
		{"gtsplit", "timer_tear_gtsplit", [][]string{{"GLOBALTIMERLO.32", "GLOBALTIMERHI.32", "CLOCKLO.64"}}, ""},
		{"gtdelayed spins between", "timer_tear_gtdelayed", [][]string{{"CLOCKLO.64"}, {"GLOBALTIMERLO.32", "CLOCKLO.64", "CLOCKLO.64", "GLOBALTIMERHI.32", "CLOCKLO.64"}}, ""},
		{"gtretry", "timer_tear_gtretry", [][]string{{"GLOBALTIMERHI.32", "GLOBALTIMERLO.32", "GLOBALTIMERHI.32", "CLOCKLO.64"}}, ""},
		{"gt64", "timer_tear_gt64", [][]string{{"GLOBALTIMERLO.64", "CLOCKLO.64"}}, ""},
		{"clock64", "timer_tear_clock64", [][]string{{"CLOCKLO.64", "CLOCKLO.64"}}, ""},
		{"steps", "timer_steps", [][]string{{"CLOCKLO.64"}, {"GLOBALTIMERLO.64", "CLOCKLO.64"}}, ""},

		// Mutants.
		{"split swapped", "timer_tear_gtsplit", [][]string{{"GLOBALTIMERHI.32", "GLOBALTIMERLO.32", "CLOCKLO.64"}}, "no loop reads"},
		{"split read in gt64", "timer_tear_gt64", [][]string{{"GLOBALTIMERLO.32", "GLOBALTIMERHI.32", "CLOCKLO.64"}}, "loop 0 reads GLOBALTIMERLO.32"},
		{"reads outside any loop", "timer_tear_gtsplit", [][]string{{"CLOCKLO.64"}}, "no loop reads"},
		{"retry missing second hi", "timer_tear_gtretry", [][]string{{"GLOBALTIMERHI.32", "GLOBALTIMERLO.32", "CLOCKLO.64"}}, "no loop reads"},
		{"clock64 split", "timer_tear_clock64", [][]string{{"CLOCKLO.32", "CLOCKHI.32", "CLOCKLO.64"}}, "reads CLOCKLO.32"},
		{"no loops", "timer_tear_clock64", nil, "no loop reads"},
		{"unknown kernel", "timer_nope", nil, "no expectation"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := judgeLoops(tt.kernel, tt.loops)
			if tt.wantErr == "" {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("err %v, want %q", err, tt.wantErr)
			}
		})
	}
}

func TestCoresident(t *testing.T) {
	tests := []struct {
		grid, perSM, sms int
		ok               bool
	}{
		{48, 1, 48, true},
		{49, 1, 48, false},
		{96, 2, 48, true},
		{1, 0, 48, false},
	}
	for _, tt := range tests {
		err := coresident("k", tt.grid, tt.perSM, tt.sms)
		if (err == nil) != tt.ok || err != nil && !strings.Contains(err.Error(), "exceeds") {
			t.Errorf("coresident(%d, %d, %d) = %v, want ok %v", tt.grid, tt.perSM, tt.sms, err, tt.ok)
		}
	}
}
