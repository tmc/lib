package cuptix

import (
	"testing"
)

func TestConfigPassBudget(t *testing.T) {
	for _, tc := range []struct {
		name          string
		mode          BenchMode
		replay        ReplayMode
		passes, limit uint
		wantErr       bool
	}{
		{"kernel internal passes", BenchKernels, KernelReplay, 4, 1, false},
		{"kernel user replay insufficient", BenchKernels, UserReplay, 4, 1, true},
		{"whole insufficient", BenchWhole, UserReplay, 4, 1, true},
		{"regions insufficient", BenchRegions, UserReplay, 4, 1, true},
		{"whole exact", BenchWhole, UserReplay, 4, 4, false},
		// The host API does not expose the exact nesting schedule. Admission
		// is not a promise of completion; Capture enforces the host bound.
		{"regions lower bound", BenchRegions, UserReplay, 1, 1, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := BenchConfig{Mode: tc.mode, ReplayMode: tc.replay, Limits: Limits{MaxPasses: tc.limit}}
			if err := c.checkPassBudget(tc.passes); (err != nil) != tc.wantErr {
				t.Fatalf("checkPassBudget(%d): %v, want error %v", tc.passes, err, tc.wantErr)
			}
		})
	}
}
